"""Low-frequency telemetry for CUDA-visible GPUs in a verified execution context."""
import csv
import json
import os
from pathlib import Path
import subprocess
import threading
import time
from .execution import require_execution_context


FIELDS=('uuid','timestamp','utilization.gpu','utilization.memory','memory.used',
        'memory.total','power.draw','clocks.sm')


def parse_gpu_samples(text):
    records=[]
    for row in csv.reader(text.splitlines(),skipinitialspace=True):
        if len(row)!=len(FIELDS):raise ValueError('Unexpected GPU telemetry schema')
        record={}
        for key,value in zip(FIELDS,row):
            value=value.strip()
            record[key]=value if key in ('uuid','timestamp') else (
                None if value.startswith('[') or value=='N/A' else float(value))
        records.append(record)
    return records


class ResourceMonitor:
    """No synchronization in the token loop; failures are visible, nonfatal evidence."""
    def __init__(self,path,interval=1.):
        if interval<1:raise ValueError('Resource sampling interval must be at least one second')
        self.path=Path(path);self.interval=interval;self.stop=threading.Event();self.thread=None
        self.execution=None

    def write(self,record):
        self.path.parent.mkdir(parents=True,exist_ok=True)
        with self.path.open('a') as stream:
            stream.write(json.dumps(dict(unix_seconds=time.time(),monotonic_seconds=time.monotonic(),
                slurm_job_id=os.environ.get('SLURM_JOB_ID'),**record))+'\n')

    def __enter__(self):
        self.execution=require_execution_context()
        import torch
        uuids=[]
        for index in range(torch.cuda.device_count()):
            value=getattr(torch.cuda.get_device_properties(index),'uuid',None)
            if value:
                value=str(value);uuids.append(value if value.startswith('GPU-') else 'GPU-'+value)
        if not uuids:
            self.write(dict(event='resource_sampling_unavailable',reason='No safely mapped allocated UUID'))
            return self
        self.write(dict(event='resource_sampling_started',allocated_gpu_uuids=uuids,
                        execution_context=self.execution.as_dict(),
                        interval_seconds=self.interval,units='memory MiB, utilization percent, power W, SM clock MHz'))
        def sample():
            while not self.stop.is_set():
                try:
                    result=subprocess.run(['nvidia-smi','--id='+','.join(uuids),
                        '--query-gpu='+','.join(FIELDS),'--format=csv,noheader,nounits'],
                        capture_output=True,text=True,check=True,timeout=5)
                    self.write(dict(event='gpu_resource_sample',gpus=parse_gpu_samples(result.stdout)))
                except (OSError,ValueError,subprocess.SubprocessError) as error:
                    self.write(dict(event='resource_sampling_error',error=repr(error)))
                self.stop.wait(self.interval)
        self.thread=threading.Thread(target=sample,name='allocated-gpu-telemetry',daemon=True)
        self.thread.start();return self

    def __exit__(self,*exc):
        self.stop.set()
        if self.thread:self.thread.join(timeout=6)
        self.write(dict(event='resource_sampling_stopped'))
