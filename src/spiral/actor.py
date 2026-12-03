"""Synchronous frozen-policy client using two anonymous pipes and an isolated runtime."""
import json
import os
from pathlib import Path
import signal
import select
import subprocess


def resolve_actor_python(python=None):
    # Resolving a venv's Python symlink selects the system interpreter and loses
    # its isolated site-packages. Preserve the executable path itself.
    if python:return str(Path(python).expanduser().absolute())
    root=os.environ.get('SPIRAL_SCRATCH')
    if not root:
        raise ValueError('Set SPIRAL_SCRATCH or supply the isolated --rollout-python interpreter')
    return str((Path(root)/'venv-vllm/bin/python').absolute())


def actor_versions(python):
    code="import importlib.metadata,json;print(json.dumps({p:importlib.metadata.version(p) for p in ['cs230-multilingual-spiral','vllm','torch','transformers','flashinfer-python','triton','nvidia-cuda-nvcc','nvidia-cuda-runtime','nvidia-cuda-crt','nvidia-nvvm']}))"
    result=subprocess.run([str(python),'-c',code],capture_output=True,text=True,check=True)
    return json.loads(result.stdout)


class Actor:
    def __init__(self,python,config_path,out,max_seqs=32,memory_fraction=.6,
                 device_uuids=None,tensor_parallel_size=1,prefill_tokens=8192,batch_invariant=None):
        if batch_invariant is not None and type(batch_invariant) is not bool:
            raise ValueError('Profiling batch_invariant must be boolean')
        profile_args=[] if batch_invariant is None else ['--profile-batch-invariant',str(batch_invariant).lower()]
        environment=os.environ.copy()
        environment['PATH']=str(Path(python).absolute().parent)+os.pathsep+environment.get('PATH','')
        if device_uuids is not None:
            if not device_uuids or any(not value.startswith('GPU-') for value in device_uuids):
                raise ValueError('Actor placement requires explicit allocated GPU UUIDs')
            environment['CUDA_VISIBLE_DEVICES']=','.join(device_uuids)
        out=Path(out);out.mkdir(parents=True,exist_ok=True)
        request_read,request_write=os.pipe();response_read,response_write=os.pipe()
        self.log=(out/'worker.log').open('a');self.number=0;self.failed=False;self.closed=False
        try:
            self.process=subprocess.Popen([str(python),'-u','-m','spiral.rollout_worker',
                '--config',str(config_path),'--request-fd',str(request_read),'--response-fd',str(response_write),
                '--progress',str(out/'progress.jsonl'),'--max-seqs',str(max_seqs),'--memory-fraction',str(memory_fraction),
                '--tensor-parallel-size',str(tensor_parallel_size),'--prefill-tokens',str(prefill_tokens),*profile_args],
                env=environment,pass_fds=(request_read,response_write),stdout=self.log,stderr=subprocess.STDOUT,start_new_session=True)
        except BaseException:
            for fd in (request_read,request_write,response_read,response_write):os.close(fd)
            self.log.close();raise
        os.close(request_read);os.close(response_write)
        self.writer=os.fdopen(request_write,'w');self.reader=os.fdopen(response_read,'r')
        try:self.provenance=self._receive(0)
        except BaseException:self.failed=True;self.close();raise

    def _receive(self,number,timeout=1800):
        if not select.select([self.reader],[],[],timeout)[0]:
            self.failed=True
            raise TimeoutError('Native rollout worker timed out; inspect its preserved log')
        line=self.reader.readline()
        if not line:
            self.failed=True;raise RuntimeError('Native rollout worker disconnected; inspect its preserved log')
        response=json.loads(line)
        if response.get('id')!=number or not response.get('ok'):
            self.failed=True;raise RuntimeError('Native rollout response failed or lost policy ordering: '+str(response.get('error')))
        return response['result']

    def request(self,command,timeout=1800,**payload):
        if self.failed or self.closed:raise RuntimeError('Native rollout client is not healthy')
        self.number+=1
        try:
            self.writer.write(json.dumps(dict(id=self.number,command=command,payload=payload),allow_nan=False)+'\n');self.writer.flush()
            return self._receive(self.number,timeout)
        except BaseException:self.failed=True;raise

    def load(self,path,step):
        self.provenance=self.request('load',path=str(Path(path).resolve()),step=step)

    def generate(self,requests):
        return self.request('generate',requests=requests,step=self.provenance['adapter_step'],
                            adapter_sha256=self.provenance.get('adapter_content_sha256'))

    def probe(self,prompt_token_ids):
        return self.request('probe',prompt_token_ids=prompt_token_ids,step=self.provenance['adapter_step'],
                            adapter_sha256=self.provenance.get('adapter_content_sha256'))

    def sleep(self):return self.request('sleep')
    def wake(self):return self.request('wake')

    def close(self):
        if self.closed:return
        try:
            if not self.failed:self.request('shutdown',timeout=5)
        except (OSError,RuntimeError,TimeoutError):pass
        finally:
            self.closed=True;self.writer.close();self.reader.close()
            try:self.process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(self.process.pid,signal.SIGTERM)
                try:self.process.wait(timeout=10)
                except subprocess.TimeoutExpired:os.killpg(self.process.pid,signal.SIGKILL);self.process.wait()
            self.log.close()

    def __enter__(self):return self
    def __exit__(self,*args):self.close()
