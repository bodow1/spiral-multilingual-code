"""One frozen policy across private actor replicas or a tensor-parallel actor."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
from pathlib import Path
import time
import threading

from .actor import Actor


def assign_requests(requests,replicas):
    """Keep exact shared prefixes together; deterministically balance groups."""
    if replicas<1:raise ValueError('Positive replica count required')
    grouped={}
    for index,request in enumerate(requests):
        grouped.setdefault(tuple(request['prompt_token_ids']),[]).append(index)
    costs=[0]*replicas;assignments=[[] for _ in range(replicas)]
    groups=sorted(grouped.values(),key=lambda indices:(
        -sum(len(requests[i]['prompt_token_ids'])+requests[i]['max_tokens'] for i in indices),indices[0]))
    for indices in groups:
        target=min(range(replicas),key=lambda i:(costs[i],i))
        assignments[target].extend(indices)
        costs[target]+=sum(len(requests[i]['prompt_token_ids'])+requests[i]['max_tokens'] for i in indices)
    return assignments


def allocated_uuids(count):
    from .execution import require_execution_context
    require_execution_context()
    import torch
    if torch.cuda.device_count()<count:raise ValueError('Requested actors exceed allocated CUDA devices')
    devices=[]
    for index in range(count):
        value=getattr(torch.cuda.get_device_properties(index),'uuid',None)
        if not value:raise ValueError('Cannot safely map an allocated CUDA device to its UUID')
        value=str(value);devices.append(value if value.startswith('GPU-') else 'GPU-'+value)
    if len(set(devices))!=count:raise ValueError('Duplicate allocated device identity')
    return devices


class ActorGroup:
    def __init__(self,python,config_path,out,max_seqs=32,memory_fraction=.6,
                 replicas=1,tensor_parallel_size=1,prefill_tokens=8192,device_uuids=None,batch_invariant=None):
        if min(replicas,tensor_parallel_size,prefill_tokens)<1:
            raise ValueError('Positive native runtime capacities required')
        count=replicas*tensor_parallel_size
        devices=device_uuids or (allocated_uuids(count) if count>1 else None)
        if devices is not None and len(devices)!=count:
            raise ValueError('Placement must match the exact requested GPU count')
        self.actors=[];self.provenance={};self.closed=False;self.failed=False;self.lock=threading.Lock()
        self.executor=ThreadPoolExecutor(max_workers=replicas,thread_name_prefix='private-actor')
        try:
            for index in range(replicas):
                placement=devices[index*tensor_parallel_size:(index+1)*tensor_parallel_size] if devices else None
                actor=Actor(python,config_path,Path(out)/f'replica-{index}',max_seqs,memory_fraction,
                    device_uuids=placement,tensor_parallel_size=tensor_parallel_size,prefill_tokens=prefill_tokens,
                    **({} if batch_invariant is None else dict(batch_invariant=batch_invariant)))
                self.actors.append(actor)
            self.refresh()
        except BaseException:self.close();raise

    def refresh(self):
        versions=[a.provenance for a in self.actors]
        identities=[(p.get('adapter_step'),json.dumps(p.get('adapter_content_sha256'),sort_keys=True)) for p in versions]
        if len(set(identities))!=1:raise ValueError('Replicas disagree on frozen policy identity')
        self.provenance=dict(versions[0],replicas=len(versions),actor_replicas=versions)

    def load(self,path,step):
        with self.operation():
            for actor in self.actors:actor.load(path,step)
            self.refresh()

    @contextmanager
    def operation(self):
        if not self.lock.acquire(blocking=False):
            raise RuntimeError('Actor group has an outstanding operation; policy publication is forbidden')
        try:
            if self.closed or self.failed:raise RuntimeError('Actor group is not healthy')
            yield
        except BaseException:
            self.failed=True;raise
        finally:self.lock.release()

    def probe(self,prompt_token_ids):
        with self.operation():return self.actors[0].probe(prompt_token_ids)

    def generate(self,requests,preferred_replica=None):
        with self.operation():return self._generate_frozen(requests,preferred_replica)

    @contextmanager
    def frozen_generation(self):
        """Keep publication forbidden between resumable generation waves."""
        with self.operation():
            yield self._generate_frozen

    def _generate_frozen(self,requests,preferred_replica=None):
        assignments=assign_requests(requests,len(self.actors))
        if preferred_replica is not None:
            if len(requests)!=1 or not 0<=preferred_replica<len(self.actors):
                raise ValueError('Replica pinning is only for one same-engine validation request')
            assignments=[[] for _ in self.actors];assignments[preferred_replica]=[0]
        started=time.monotonic();pending=[]
        for replica,indices in enumerate(assignments):
            if indices:
                pending.append((replica,indices,self.executor.submit(
                    self.actors[replica].generate,[requests[i] for i in indices])))
        results=[None]*len(requests)
        # Every submitted RPC is drained, including after another replica fails.
        # The caller cannot publish a new policy while any old request is live.
        error=None
        for replica,indices,future in pending:
            try:
                outputs=future.result()
                if len(outputs)!=len(indices):raise ValueError('Actor replica lost a request')
                for index,result in zip(indices,outputs):
                    result['runtime']=dict(result['runtime'],replica=replica,
                        worker_batch_wall_seconds=result['runtime']['batch_wall_seconds'])
                    results[index]=result
            except BaseException as failure:
                if error is None:error=failure
        if error is not None:raise error
        elapsed=time.monotonic()-started
        for result in results:
            result['runtime'].update(batch_wall_seconds=elapsed,batch_size=len(requests),
                replica_count=len(self.actors),elapsed_attribution='equal share of whole actor-group wall time')
            result['elapsed_seconds']=elapsed/len(requests)
        return results

    def sleep(self):
        with self.operation():
            for actor in self.actors:actor.sleep()

    def wake(self):
        with self.operation():
            for actor in self.actors:actor.wake()

    def close(self):
        with self.lock:
            if self.closed:return
            self.closed=True
            self.executor.shutdown(wait=True,cancel_futures=True)
            for actor in self.actors:actor.close()
