"""Private pipe worker for the separate vLLM interpreter; no public server."""
import argparse
import json
import os
from pathlib import Path
import traceback
import subprocess


def configure_runtime(prepare_linker=False, cpus=None):
    """Expose the official pip CUDA toolkit only inside this private worker."""
    from importlib.metadata import distribution,version
    compiler=distribution('nvidia-cuda-nvcc')
    components={name:version(name) for name in ('nvidia-cuda-runtime','nvidia-cuda-crt','nvidia-nvvm')}
    if any(value.split('.')[:2]!=compiler.version.split('.')[:2] for value in components.values()):
        raise ValueError('CUDA compiler, runtime headers, CRT and NVVM must share a major/minor release')
    paths=[Path(compiler.locate_file(p)) for p in compiler.files
           if Path(p).name=='nvcc' and Path(p).parent.name=='bin']
    if len(paths)!=1 or not paths[0].is_file():
        raise ValueError('The isolated native runtime needs its official NVIDIA nvcc package')
    root=paths[0].parent.parent
    if not (root/'include/cuda.h').is_file():
        raise ValueError('Native CUDA toolkit headers are missing from the isolated runtime')
    driver=None
    if prepare_linker:
        def alias(path,target):
            if path.exists() or path.is_symlink():
                if path.resolve()!=target.resolve():raise ValueError('Conflicting private CUDA library alias')
            else:path.symlink_to(target)
        alias(root/'lib64',root/'lib')
        alias(root/'lib/libcudart.so',root/'lib/libcudart.so.13')
        cache=subprocess.run(['/sbin/ldconfig','-p'],capture_output=True,text=True,check=True).stdout
        candidates=[Path(line.split('=>')[-1].strip()) for line in cache.splitlines()
                    if 'libcuda.so.1 ' in line and 'x86-64' in line]
        driver=next((p for p in candidates if p.is_file()),None)
        if driver is None:raise ValueError('Allocated node CUDA driver library is absent from the linker cache')
        alias(root/'lib/libcuda.so',driver)
    os.environ['CUDA_HOME']=str(root)
    os.environ['PATH']=str(root/'bin')+os.pathsep+os.environ.get('PATH','')
    os.environ['OMP_NUM_THREADS']='1'
    os.environ['MAX_JOBS']=str(cpus) if cpus is not None else os.environ.get('SLURM_CPUS_PER_TASK','8')
    if os.environ.get('SPIRAL_SCRATCH'):
        os.environ['FLASHINFER_WORKSPACE_BASE']=str(Path(os.environ['SPIRAL_SCRATCH'])/'cache/flashinfer-workspace')
    return dict(cuda_home=str(root),nvcc_package_version=compiler.version,
                cuda_components=components,omp_num_threads=1,compile_max_jobs=int(os.environ['MAX_JOBS']),
                flashinfer_workspace_base=os.environ.get('FLASHINFER_WORKSPACE_BASE'),
                allocated_node_driver_library=str(driver) if driver else None)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',required=True)
    parser.add_argument('--request-fd',type=int,required=True)
    parser.add_argument('--response-fd',type=int,required=True)
    parser.add_argument('--progress',required=True)
    parser.add_argument('--max-seqs',type=int,default=32)
    parser.add_argument('--memory-fraction',type=float,default=.6)
    parser.add_argument('--tensor-parallel-size',type=int,default=1)
    parser.add_argument('--prefill-tokens',type=int,default=8192)
    parser.add_argument('--profile-batch-invariant',choices=('true','false'))
    args=parser.parse_args()
    from .execution import require_execution_context
    execution=require_execution_context()
    runtime=configure_runtime(prepare_linker=True,cpus=execution.cpus)
    from .config import TrainConfig
    from .vllm_backend import VLLMBackend
    reader=os.fdopen(args.request_fd,'r');writer=os.fdopen(args.response_fd,'w')

    def send(payload):
        writer.write(json.dumps(payload,allow_nan=False)+'\n');writer.flush()

    backend=None
    try:
        print(json.dumps(dict(event='execution_context',**execution.as_dict())),flush=True)
        backend=VLLMBackend(TrainConfig.load(args.config),progress_path=args.progress,
                           max_num_seqs=args.max_seqs,gpu_memory_utilization=args.memory_fraction,
                           tensor_parallel_size=args.tensor_parallel_size,max_num_batched_tokens=args.prefill_tokens,
                           **({} if args.profile_batch_invariant is None else
                              dict(batch_invariant=args.profile_batch_invariant=='true')))
        backend.provenance['native_process_environment']=runtime
        send(dict(id=0,ok=True,result=backend.provenance))
        for line in reader:
            request=json.loads(line);command=request['command'];payload=request.get('payload',{})
            if command!='shutdown':execution.check_deadline()
            if command=='load':
                backend.load_adapter(payload['path'],payload['step']);result=backend.provenance
            elif command in ('generate','probe'):
                if payload['step']!=backend.adapter_step or payload['adapter_sha256']!=backend.provenance.get('adapter_content_sha256'):
                    raise ValueError('Request policy identity differs from the loaded frozen adapter')
                result=backend.generate_tokenized(payload['requests']) if command=='generate' else backend.probe(payload['prompt_token_ids'])
            elif command=='sleep':
                backend.llm.sleep(level=1,mode='wait');result={'sleeping':True}
            elif command=='wake':
                if backend.llm.wake_up() is False:raise RuntimeError('Actor failed to wake completely')
                result={'sleeping':False}
            elif command=='shutdown':
                send(dict(id=request['id'],ok=True,result={'closed':True}));break
            else:raise ValueError('Unknown private rollout command')
            send(dict(id=request['id'],ok=True,result=result))
    except BaseException as error:
        send(dict(id=locals().get('request',{}).get('id',0),ok=False,error=repr(error)))
        traceback.print_exc()
        raise
    finally:
        reader.close();writer.close()
        del backend


if __name__=='__main__':main()
