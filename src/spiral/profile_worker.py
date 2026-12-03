"""Optional vLLM 0.32 GPU worker for paired runtime profiling only.

Imported by vLLM only when the profile explicitly selects worker_cls. No model,
training, sampling or attention implementation is replaced.
"""
import torch
from vllm import envs
from vllm.utils.torch_utils import is_torch_equal_or_newer
from vllm.v1.worker.gpu_worker import Worker


class PrecisionWorker(Worker):
    def init_device(self):
        torch.backends.cuda.preferred_blas_library(backend='cublaslt')
        self._profile_blas_preference()
        disabled=(False,False) if is_torch_equal_or_newer('2.10.0') else False
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=disabled
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=disabled
        result=super().init_device()
        self.profile_precision()
        return result

    def _profile_blas_preference(self):
        preference=torch.backends.cuda.preferred_blas_library()
        if preference!=torch._C._BlasBackend.Cublaslt:
            raise RuntimeError('Profiling requires verified cuBLASLt BLAS preference')
        return preference.name

    def profile_precision(self):
        preference=self._profile_blas_preference()
        flags={}
        for dtype in ('fp16','bf16'):
            value=getattr(torch.backends.cuda.matmul,f'allow_{dtype}_reduced_precision_reduction')
            if value is not False and value!=(False,False):
                raise RuntimeError('Profiling reduced-precision reduction policy changed in GPU worker')
            flags[f'{dtype}_reduced_precision_reduction']=value
        return dict(batch_invariant=bool(envs.VLLM_BATCH_INVARIANT),blas_preference=preference,**flags)
