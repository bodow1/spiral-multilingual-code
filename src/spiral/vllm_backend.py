"""Optional native CUDA inference backend; no training objective or verifier here.

Install in its own vLLM environment. The learner's pinned Torch/Transformers
environment is deliberately separate. Real-model numeric parity is an acceptance
gate, especially because vLLM's actor adapters use BF16 rather than PEFT's FP32.
"""
import hashlib
import importlib.metadata
import json
import math
import os
import sys
from pathlib import Path
import time

from .backend import ProgressBackend,allocated_gpu_uuid


def kv_cache_metadata(llm):
    """Read the post-startup engine handshake, never a guessed GPU capacity.

    vLLM 0.32 synchronizes these fields in MPClient._apply_ready_response.
    kv_cache_size_tokens is per engine (unlike DP-summed num_gpu_blocks).
    """
    config=getattr(getattr(llm,'llm_engine',None),'vllm_config',None)
    cache=getattr(config,'cache_config',None)
    capacity=getattr(cache,'kv_cache_size_tokens',None)
    block=getattr(cache,'block_size',None)
    valid=lambda value:type(value) is int and value>0
    return dict(kv_cache_capacity_tokens=capacity if valid(capacity) else None,
        kv_cache_block_size=block if valid(block) else None,
        prefix_caching=getattr(cache,'enable_prefix_caching',None) is True,
        kv_cache_capacity_source='vllm_config.cache_config post-initialization handshake')


def adapter_identity(path, config):
    root=Path(path)
    metadata=json.loads((root/'adapter_config.json').read_text())
    if (metadata['r'],metadata['lora_alpha'],set(metadata['target_modules'])) != (
            config.lora_rank,config.lora_alpha,set(config.lora_targets)):
        raise ValueError('Adapter rank/scaling/target modules differ from project configuration')
    if (metadata.get('use_dora') or metadata.get('use_rslora') or metadata.get('lora_dropout',0)!=0
            or metadata.get('bias','none')!='none' or metadata.get('modules_to_save')):
        raise ValueError('The configured project uses ordinary LoRA only')
    hashes={}
    for p in sorted(root.iterdir()):
        if p.is_file():
            h=hashlib.sha256()
            with p.open('rb') as stream:
                for chunk in iter(lambda:stream.read(1024*1024),b''):h.update(chunk)
            hashes[p.name]=h.hexdigest()
    if 'adapter_model.safetensors' not in hashes:
        raise ValueError('Only our local safetensors adapters are supported')
    return hashes


def sampled_output(output, prompt_ids, cap, eos):
    """Require every actual sampled token's likelihood, including sampled EOS."""
    if list(output.prompt_token_ids)!=prompt_ids or len(output.outputs)!=1:
        raise ValueError('vLLM prompt/order or output count differs from the request')
    sample=output.outputs[0];ids=list(sample.token_ids)
    if not ids or len(ids)>cap or sample.logprobs is None or len(sample.logprobs)!=len(ids):
        raise ValueError('Missing or misaligned sampled-token likelihoods')
    if any(t in eos for t in ids[:-1]):
        raise ValueError('Unexpected post-EOS tokens in vLLM response')
    log_probs=[]
    for token,probabilities in zip(ids,sample.logprobs):
        if token not in probabilities:
            raise ValueError('Sampled token missing from vLLM likelihood response')
        value=float(probabilities[token].logprob)
        if not math.isfinite(value) or value>1e-6:
            raise ValueError('Sampling response is not a finite normalized log probability')
        log_probs.append(value)
    if ids[-1] in eos:
        reason='eos'
    elif sample.finish_reason=='length' and len(ids)==cap:
        reason='length'
    else:
        raise ValueError('Unexpected early stopping rule; prompts/caps must remain intact')
    timing={}
    metrics=getattr(output,'metrics',None)
    if metrics is not None:
        for key in ('queued_ts','scheduled_ts','first_token_ts','last_token_ts',
                    'first_token_latency','num_preemptions',
                    'arrival_time','first_scheduled_time','first_token_time','finished_time'):
            value=getattr(metrics,key,None)
            if value is not None:timing[key]=float(value)
        for name,start,end in [('queue_seconds','queued_ts','scheduled_ts'),
                               ('scheduled_to_first_token_seconds','scheduled_ts','first_token_ts'),
                               ('decode_seconds','first_token_ts','last_token_ts')]:
            if start in timing and end in timing:
                duration=timing[end]-timing[start]
                if duration<0:raise ValueError('Invalid native monotonic request timing')
                timing[name]=duration
    return dict(generated_token_ids=ids,generated_tokens=len(ids),sampling_log_probs=log_probs,
                input_tokens=len(prompt_ids),input_token_sha256=hashlib.sha256(
                    json.dumps(prompt_ids,separators=(',',':')).encode()).hexdigest(),finish_reason=reason,
                input_cached_tokens=getattr(output,'num_cached_tokens',None),request_timing=timing)


class VLLMBackend(ProgressBackend):
    """Synchronous frozen-adapter groups with independent per-request seeds."""
    mock=False

    def __init__(self,config,device='cuda',adapter=None,inference_dtype=None,progress_path=None,
                 max_model_len=65536,max_num_seqs=32,gpu_memory_utilization=.8,
                 tensor_parallel_size=1,max_num_batched_tokens=8192,batch_invariant=None):
        config.validate()
        if device not in ('auto','cuda') or (inference_dtype or config.dtype)!='bfloat16':
            raise ValueError('This vLLM path requires explicit unquantized CUDA BF16')
        if (min(max_model_len,max_num_seqs,tensor_parallel_size,max_num_batched_tokens)<1 or
                not 0<gpu_memory_utilization<1):
            raise ValueError('Invalid runtime capacity settings')
        if batch_invariant is not None and type(batch_invariant) is not bool:
            raise ValueError('Profiling batch_invariant must be boolean')
        invariant=True if batch_invariant is None else batch_invariant
        requested='1' if invariant else '0'
        if 'vllm' in sys.modules and os.environ.get('VLLM_BATCH_INVARIANT')!=requested:
            raise ValueError(f'Set VLLM_BATCH_INVARIANT={requested} before importing vLLM; use a fresh process')
        os.environ['VLLM_BATCH_INVARIANT']=requested
        os.environ['VLLM_NO_USAGE_STATS']='1'
        from transformers import AutoTokenizer,GenerationConfig
        from vllm import LLM
        self.config=config;self.context=max_model_len;self.adapter_request=None
        self.adapter_step=-1;self.busy=False;self.failed=False
        self.progress_path=Path(progress_path) if progress_path else None
        self.tokenizer=AutoTokenizer.from_pretrained(config.model,revision=config.revision,trust_remote_code=False)
        eos=GenerationConfig.from_pretrained(config.model,revision=config.revision).eos_token_id
        self.eos=eos if isinstance(eos,list) else [eos]
        self.provenance=dict(backend='vllm',model=config.model,revision=config.revision,
            dtype='bfloat16',adapter_compute_dtype='bfloat16',learner_adapter_dtype='float32',
            adapter_numeric_parity='requires real-model acceptance; not assumed',
            project_config=config.to_dict(),max_model_len=max_model_len,max_num_seqs=max_num_seqs,
            tensor_parallel_size=tensor_parallel_size,max_num_batched_tokens=max_num_batched_tokens,
            generation_config='vllm',logprobs_mode='raw_logprobs',eos_token_ids=self.eos,
            sampling=dict(temperature=1.,top_p=1.,top_k=-1,min_p=0.,repetition_penalty=1.,
                          frequency_penalty=0.,presence_penalty=0.,use_fp64_gumbel=False),
            gpu_memory_utilization=gpu_memory_utilization,batch_invariant=invariant,
            quantization=None,kv_cache_dtype='auto/BF16',speculative_decoding=False,
            source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            adapter_step=-1,adapter_content_sha256=None,
            versions={p:importlib.metadata.version(p) for p in ('cs230-multilingual-spiral','vllm','torch','transformers')})
        profile_worker='spiral.profile_worker.PrecisionWorker'
        self.llm=LLM(**({} if batch_invariant is None else dict(worker_cls=profile_worker)),model=config.model,revision=config.revision,tokenizer_revision=config.revision,
            trust_remote_code=False,dtype='bfloat16',quantization=None,kv_cache_dtype='auto',
            max_model_len=max_model_len,max_num_seqs=max_num_seqs,max_num_batched_tokens=max_num_batched_tokens,
            tensor_parallel_size=tensor_parallel_size,distributed_executor_backend='mp' if tensor_parallel_size>1 else None,
            gpu_memory_utilization=gpu_memory_utilization,enable_chunked_prefill=True,
            enable_prefix_caching=True,enable_lora=True,max_lora_rank=config.lora_rank,max_loras=1,
            max_cpu_loras=1,lora_dtype='bfloat16',enable_sleep_mode=True,
            disable_log_stats=False,
            generation_config='vllm',logprobs_mode='raw_logprobs',use_fp64_gumbel=False,seed=config.seed)
        if batch_invariant is not None:
            values=self.llm.collective_rpc('profile_precision',timeout=30)
            keys={'batch_invariant','blas_preference','fp16_reduced_precision_reduction','bf16_reduced_precision_reduction'}
            if (not isinstance(values,list) or len(values)!=tensor_parallel_size or not values
                    or not isinstance(values[0],dict) or set(values[0])!=keys
                    or values[0]['batch_invariant'] is not invariant
                    or values[0]['blas_preference']!='Cublaslt'
                    or any(values[0][key] is not False and values[0][key]!=(False,False)
                           for key in keys-{'batch_invariant','blas_preference'})
                    or any(v!=values[0] for v in values)):
                raise RuntimeError('Profiling workers disagree with the required precision/invariance policy')
            self.provenance['profiling_precision']=dict(worker_cls=profile_worker,workers=values,
                policy='cuBLASLt preferred; FP16/BF16 reduced-precision reductions disabled in each GPU worker before model loading')
        self.provenance.update(kv_cache_metadata(self.llm))
        if adapter:self.load_adapter(adapter,0)

    def load_adapter(self,path,step):
        if self.busy or self.failed or step<=self.adapter_step:
            raise ValueError('Adapter publication requires an idle healthy engine and increasing immutable step IDs')
        from vllm.lora.request import LoRARequest
        started=time.monotonic()
        hashes=adapter_identity(path,self.config)
        request=LoRARequest(f'policy-step-{step}',step+1,str(Path(path).resolve()))
        if not self.llm.llm_engine.add_lora(request):
            self.failed=True;raise RuntimeError('Native engine did not acknowledge adapter publication')
        if step+1 not in self.llm.llm_engine.list_loras():
            self.failed=True;raise RuntimeError('Published native adapter is not registered')
        if not self.llm.reset_prefix_cache():
            self.failed=True;raise RuntimeError('Frozen-policy prefix cache reset was not acknowledged')
        self.adapter_request=request
        self.adapter_step=step
        self.provenance.update(adapter=str(Path(path).resolve()),adapter_step=step,adapter_content_sha256=hashes,
            adapter_publication_seconds=time.monotonic()-started,
            adapter_publication='engine acknowledgement and registered ID; idle prefix cache reset')

    def generate(self,messages,max_tokens,seed):
        return self.generate_many([(messages,max_tokens,seed)])[0]

    def probe(self,prompt_ids):
        """One-token greedy calibration; never used as a research rollout."""
        from vllm import SamplingParams
        if self.busy or self.failed or not prompt_ids or len(prompt_ids)+1>self.context:
            raise ValueError('Invalid or concurrent native numeric probe')
        output=self.llm.generate([{'prompt_token_ids':prompt_ids}],SamplingParams(
            temperature=0.,top_p=1.,top_k=-1,min_p=0.,max_tokens=1,logprobs=20,
            seed=self.config.seed,stop_token_ids=self.eos,detokenize=False),
            lora_request=self.adapter_request,use_tqdm=False)[0]
        sample=output.outputs[0]
        return dict(greedy_token=int(sample.token_ids[0]),
                    logprobs={str(k):float(v.logprob) for k,v in sample.logprobs[0].items()})

    def memory(self):
        gpu=allocated_gpu_uuid()
        if not gpu:return {'nvml_memory_status':'no safely mapped allocated UUID'}
        import pynvml
        try:
            pynvml.nvmlInit();handle=pynvml.nvmlDeviceGetHandleByUUID(gpu)
            info=pynvml.nvmlDeviceGetMemoryInfo(handle)
            return dict(nvml_allocated_gpu_used_bytes=info.used,nvml_allocated_gpu_total_bytes=info.total)
        except pynvml.NVMLError as error:
            return dict(nvml_memory_error=str(error))

    def generate_many(self,requests):
        tokenized=[]
        for messages,cap,seed in requests:
            text=self.tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
            tokenized.append(dict(prompt_token_ids=self.tokenizer(text)['input_ids'],max_tokens=cap,seed=seed))
        results=self.generate_tokenized(tokenized)
        for result in results:
            result['text']=self.tokenizer.decode(result['generated_token_ids'],skip_special_tokens=True)
        return results

    def generate_tokenized(self,requests):
        from vllm import SamplingParams
        if self.busy or self.failed:raise ValueError('Rollout engine unavailable; do not change frozen policy mid-flight')
        prompts=[];parameters=[]
        for request in requests:
            ids=list(request['prompt_token_ids']);cap=request['max_tokens'];seed=request['seed']
            if not ids or cap<1 or len(ids)+cap>self.context:
                raise ValueError('Context overflow/invalid cap; never truncate prompt evidence')
            prompts.append(ids)
            parameters.append(SamplingParams(n=1,temperature=1.,top_p=1.,top_k=-1,min_p=0.,
                seed=seed,max_tokens=cap,min_tokens=0,logprobs=0,stop_token_ids=self.eos,
                detokenize=False,
                presence_penalty=0.,frequency_penalty=0.,repetition_penalty=1.,ignore_eos=False))
        if not requests:return []
        self.busy=True;started=time.monotonic()
        self.emit(dict(event='generation_batch_started',requests=len(requests),
                       input_tokens=sum(map(len,prompts)),output_caps=[r['max_tokens'] for r in requests]))
        try:
            outputs=self.llm.generate([{'prompt_token_ids':p} for p in prompts],parameters,
                                     lora_request=self.adapter_request,use_tqdm=False)
            if len(outputs)!=len(requests):raise ValueError('vLLM lost a request')
            results=[];elapsed=time.monotonic()-started
            for output,prompt,request in zip(outputs,prompts,requests):
                result=sampled_output(output,prompt,request['max_tokens'],self.eos)
                result.update(seed=request['seed'],mock=False,elapsed_seconds=elapsed/len(requests),
                    runtime=dict(batch_wall_seconds=elapsed,batch_size=len(requests),
                                 elapsed_attribution='equal share of group wall time'))
                results.append(result)
            self.emit(dict(event='generation_batch_complete',requests=len(results),
                           generated_tokens=sum(r['generated_tokens'] for r in results),elapsed_seconds=elapsed))
            return results
        except BaseException:
            self.failed=True
            raise
        finally:self.busy=False
