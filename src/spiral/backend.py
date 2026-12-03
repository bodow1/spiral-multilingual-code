import importlib.metadata
import platform
import hashlib
from pathlib import Path
import time
import json
import os


def allocated_gpu_uuid():
    """CUDA-visible device zero is allocated; Slurm's host ordinal may be remapped."""
    import torch
    value=getattr(torch.cuda.get_device_properties(0),'uuid',None)
    if value:
        text=str(value)
        return text if text.startswith('GPU-') else 'GPU-'+text
    value=os.environ.get('CUDA_VISIBLE_DEVICES','').split(',')[0]
    return value if value.startswith('GPU-') else None


def mps_memory():
    import torch
    return {'mps_allocated_bytes': torch.mps.current_allocated_memory(),
            'mps_driver_bytes': torch.mps.driver_allocated_memory(),
            'mps_recommended_max_bytes': torch.mps.recommended_max_memory()}


def fused_cuda_attention(device, attention):
    """Prevent a silent quadratic CUDA math-attention fallback for SDPA jobs."""
    if device != 'cuda' or attention != 'sdpa':
        return None
    import torch
    torch.backends.cuda.enable_flash_sdp(True)
    torch.backends.cuda.enable_mem_efficient_sdp(True)
    torch.backends.cuda.enable_math_sdp(False)
    return {'flash': torch.backends.cuda.flash_sdp_enabled(),
            'memory_efficient': torch.backends.cuda.mem_efficient_sdp_enabled(),
            'math_fallback': torch.backends.cuda.math_sdp_enabled()}


def prefill_cache(model, inputs, chunk_tokens, observe=None):
    """Cache all but the final prompt token without a full-prompt Q x K workspace.

    generate() receives the original prompt and processes its one uncached token.
    Absolute positions and the complete prefix mask preserve causal context.
    This inference-only helper is tested against one-shot Qwen3 forward/generation.
    """
    import torch
    from transformers import DynamicCache
    if chunk_tokens < 1:
        raise ValueError('Positive prefill chunk size required')
    ids, mask = inputs['input_ids'], inputs['attention_mask']
    if ids.shape[0] != 1 or ids.shape != mask.shape or not bool(mask.all()):
        raise ValueError('Chunked prefill requires one unpadded prompt')
    cache = DynamicCache()
    end_prefix = ids.shape[1] - 1
    with torch.inference_mode():
        for start in range(0, end_prefix, chunk_tokens):
            end = min(start + chunk_tokens, end_prefix)
            positions = torch.arange(start, end, device=ids.device)
            output = model(input_ids=ids[:, start:end], attention_mask=mask[:, :end],
                           position_ids=positions.unsqueeze(0), cache_position=positions,
                           past_key_values=cache, use_cache=True, logits_to_keep=1)
            cache = output.past_key_values
            del output
            if observe:
                observe(end, end_prefix)
    return cache


class GenerationProgress:
    """Non-stopping progress observer; journal partial token IDs for inspection."""
    def __init__(self, prompt_tokens, seed, emit):
        self.prompt_tokens, self.seed, self.emit = prompt_tokens, seed, emit
        self.started = self.last = time.monotonic()

    def __call__(self, input_ids, scores, **kwargs):
        now = time.monotonic()
        if now - self.last >= 30:
            self.observe(input_ids[0, self.prompt_tokens:].tolist())
        return False

    def observe(self, ids):
        now = time.monotonic()
        if now - self.last >= 30:
            self.emit({'event': 'generation_progress', 'seed': self.seed,
                       'generated_tokens': len(ids), 'elapsed_seconds': now - self.started,
                       'partial_generated_token_ids': list(ids)})
            self.last = now


def append_stream_token(ids, response, budget):
    """Count each sampled token, including EOS, once across streaming updates."""
    position, token = response.generation_tokens, int(response.token)
    if not 1 <= position <= budget:
        raise ValueError('Invalid streaming generation position')
    if position == len(ids) + 1:
        ids.append(token)
    elif position != len(ids) or token != ids[-1]:
        raise ValueError('Inconsistent or missing streaming token')


class ProgressBackend:
    def memory(self):
        return {}

    def emit(self, event):
        if self.progress_path is None:
            return
        event = dict(event, time_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), **self.memory())
        self.progress_path.parent.mkdir(parents=True, exist_ok=True)
        with self.progress_path.open('a') as f:
            f.write(json.dumps(event) + '\n')
        print(json.dumps({k: v for k, v in event.items() if k != 'partial_generated_token_ids'}), flush=True)


class MockBackend:
    mock = True
    provenance = {'backend': 'mock', 'warning': 'Synthetic fixtures only; NOT research results'}

    def generate(self, messages, max_tokens, seed):
        ids = [11, 12, 13][:max_tokens]
        return {'text': r'Fixture only. \boxed{2}', 'generated_token_ids': ids,
                'generated_tokens': len(ids), 'input_tokens': 0, 'finish_reason': 'mock',
                'elapsed_seconds': 0, 'seed': seed, 'mock': True}


class TransformersBackend(ProgressBackend):
    """Inference uses the same model, precision and sampling contract as training."""
    mock = False

    def __init__(self, config, device='auto', adapter=None, inference_dtype=None, progress_path=None):
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
        config.validate()
        if device == 'auto':
            device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
        actual_dtype = inference_dtype or config.dtype
        if actual_dtype not in ('float32', 'float16', 'bfloat16'):
            raise ValueError('Unsupported explicit inference precision')
        if device == 'mps' and actual_dtype == 'bfloat16':
            try:
                torch.empty((), device='mps', dtype=torch.bfloat16)
            except (RuntimeError, TypeError) as e:
                raise ValueError(f'MPS could not initialize the requested BF16 precision: {e}') from e
        self.device = device
        cuda_attention = fused_cuda_attention(device, config.attention)
        self.prefill_chunk_tokens = 512 if device == 'mps' else None
        self.source_sha256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        self.progress_path = Path(progress_path) if progress_path else None
        loaded = time.monotonic()
        self.tokenizer = AutoTokenizer.from_pretrained(config.model, revision=config.revision, trust_remote_code=False)
        dtype = getattr(torch, actual_dtype)
        self.model = AutoModelForCausalLM.from_pretrained(config.model, revision=config.revision,
                torch_dtype=dtype, attn_implementation=config.attention, trust_remote_code=False).to(device).eval()
        adapter_hashes = None
        if adapter:
            root = Path(adapter)
            if not root.is_dir():
                raise ValueError('Adapter must be a local directory')
            adapter_hashes = {}
            for path in sorted(root.rglob('*')):
                if path.is_file():
                    h = hashlib.sha256()
                    with path.open('rb') as f:
                        for chunk in iter(lambda: f.read(1024 * 1024), b''):
                            h.update(chunk)
                    adapter_hashes[str(path.relative_to(root))] = h.hexdigest()
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter).eval()
        eos = self.model.generation_config.eos_token_id
        self.eos = eos if isinstance(eos, list) else [eos]
        self.provenance = {'backend': 'transformers', 'model': config.model, 'revision': config.revision,
                'adapter': adapter, 'adapter_content_sha256': adapter_hashes,
                'project_config': config.to_dict(),
                'sampling': {'temperature': 1., 'top_p': 1., 'top_k': 0, 'do_sample': True},
                'device': device, 'dtype': str(dtype), 'attention': config.attention, 'thinking': False,
                'cuda_attention_policy': cuda_attention,
                'precision_override': inference_dtype,
                'mps_high_watermark_ratio': os.environ.get('PYTORCH_MPS_HIGH_WATERMARK_RATIO') if device == 'mps' else None,
                'mps_low_watermark_ratio': os.environ.get('PYTORCH_MPS_LOW_WATERMARK_RATIO') if device == 'mps' else None,
                'eos_token_ids': self.eos, 'python': platform.python_version(),
                'versions': {p: importlib.metadata.version(p) for p in
                             ['cs230-multilingual-spiral', 'torch', 'transformers', 'huggingface-hub']}}
        self.emit({'event': 'model_loaded', 'load_seconds': time.monotonic() - loaded,
                   'model': config.model, 'revision': config.revision, 'device': device, 'dtype': actual_dtype})

    def memory(self):
        if self.device == 'mps':
            return mps_memory()
        if self.device == 'cuda':
            import torch
            return {'cuda_allocated_bytes': torch.cuda.memory_allocated(),
                    'cuda_reserved_bytes': torch.cuda.memory_reserved(),
                    'cuda_peak_allocated_bytes': torch.cuda.max_memory_allocated()}
        return {}

    def generate(self, messages, max_tokens, seed):
        import torch
        from transformers import set_seed, StoppingCriteriaList
        set_seed(seed)
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False,
                add_generation_prompt=True, enable_thinking=False)
        inputs = self.tokenizer(prompt, return_tensors='pt').to(self.device)
        n = inputs['input_ids'].shape[1]
        input_hash = hashlib.sha256(json.dumps(inputs['input_ids'][0].tolist(), separators=(',', ':')).encode()).hexdigest()
        context = getattr(self.model.config, 'max_position_embeddings', None)
        if context and n + max_tokens > context:
            raise ValueError(f'Context overflow: {n} input + {max_tokens} output > {context}; no silent truncation')
        start = time.monotonic()
        self.emit({'event': 'generation_started', 'seed': seed, 'input_tokens': n, 'output_cap': max_tokens})
        observer = GenerationProgress(n, seed, self.emit)
        pad = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else self.tokenizer.eos_token_id
        with torch.inference_mode():
            cache_args = {}
            chunk_tokens = self.prefill_chunk_tokens if self.prefill_chunk_tokens and n > self.prefill_chunk_tokens else None
            if chunk_tokens:
                last_observed = time.monotonic()

                def observe_prefill(done, total):
                    nonlocal last_observed
                    now = time.monotonic()
                    if now - last_observed >= 30 or done == total:
                        self.emit({'event': 'prefill_progress', 'seed': seed,
                                   'prefilled_tokens': done, 'total_prefix_tokens': total,
                                   'chunk_tokens': chunk_tokens, 'elapsed_seconds': now - start})
                        last_observed = now

                cache_args['past_key_values'] = prefill_cache(self.model, inputs, chunk_tokens, observe_prefill)
            output = self.model.generate(**inputs, **cache_args, max_new_tokens=max_tokens, do_sample=True,
                    temperature=1., top_p=1., top_k=0, min_p=None, typical_p=1.,
                    repetition_penalty=1., no_repeat_ngram_size=0, min_new_tokens=0, min_length=0,
                    forced_bos_token_id=None, forced_eos_token_id=None,
                    suppress_tokens=None, begin_suppress_tokens=None,
                    stopping_criteria=StoppingCriteriaList([observer]) if self.progress_path else None,
                    eos_token_id=self.eos, pad_token_id=pad, use_cache=True)
        ids = output[0, n:].tolist()
        self.emit({'event': 'generation_complete', 'seed': seed, 'generated_tokens': len(ids),
                   'elapsed_seconds': time.monotonic() - start})
        return {'text': self.tokenizer.decode(ids, skip_special_tokens=True), 'generated_token_ids': ids,
                'generated_tokens': len(ids), 'input_tokens': n,
                'input_token_sha256': input_hash,
                'finish_reason': 'eos' if ids and ids[-1] in self.eos else 'length',
                'elapsed_seconds': time.monotonic() - start, 'seed': seed, 'mock': False,
                'runtime': {'prefill_chunk_tokens': chunk_tokens, 'backend_source_sha256': self.source_sha256}}


class MLXBackend(ProgressBackend):
    """Native unquantized BF16 base-model inference; shared experiment/grade/cache path."""
    mock = False

    def __init__(self, config, device='auto', adapter=None, inference_dtype=None, progress_path=None):
        config.validate()
        if adapter:
            raise ValueError('MLX base-model inference does not load PEFT adapters; use the Transformers backend')
        if device not in ('auto', 'mps') or platform.system() != 'Darwin':
            raise ValueError('Native MLX inference requires an Apple-silicon Mac GPU')
        if config.dtype != 'bfloat16' or inference_dtype not in (None, 'bfloat16'):
            raise ValueError('Native project inference requires original BF16 weights; no implicit precision conversion')
        import mlx.core as mx
        from mlx.utils import tree_flatten
        from mlx_lm import load
        from huggingface_hub import snapshot_download
        if not mx.metal.is_available():
            raise ValueError('MLX Metal device unavailable')
        self.progress_path = Path(progress_path) if progress_path else None
        self.device = 'mlx_gpu'
        self.source_sha256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        self.prefill_chunk_tokens = 2048
        started = time.monotonic()
        path = Path(snapshot_download(config.model, revision=config.revision,
                    allow_patterns=['*.json', '*.safetensors', '*.model', '*.txt', '*.tiktoken']))
        metadata = json.loads((path / 'config.json').read_text())
        if metadata.get('quantization') or metadata.get('quantization_config'):
            raise ValueError('Quantized weights are outside this inference contract')
        self.context = metadata['max_position_embeddings']
        self.model, self.tokenizer = load(str(path), tokenizer_config={'trust_remote_code': False})
        parameters = tree_flatten(self.model.parameters())
        if any(p.dtype != mx.bfloat16 for _, p in parameters):
            raise ValueError('Expected every original model parameter to remain BF16')
        eos = json.loads((path / 'generation_config.json').read_text())['eos_token_id']
        self.eos = eos if isinstance(eos, list) else [eos]
        initial_eos = sorted(self.tokenizer.eos_token_ids)
        self.tokenizer.eos_token_ids = self.eos
        if set(self.tokenizer.eos_token_ids) != set(self.eos):
            raise ValueError('MLX tokenizer EOS differs from the pinned generation config')
        self.provenance = {'backend': 'mlx', 'model': config.model, 'revision': config.revision,
            'adapter': None, 'project_config': config.to_dict(), 'device': self.device,
            'dtype': 'bfloat16', 'attention': 'mlx.fast.scaled_dot_product_attention',
            'configured_attention': config.attention, 'thinking': False,
            'sampling': {'temperature': 1., 'top_p': 1., 'top_k': 0, 'min_p': 0.,
                         'do_sample': True, 'logits_dtype': 'float32', 'rng': 'mlx.random.seed'},
            'precision_override': inference_dtype, 'quantized': False, 'kv_bits': None,
            'max_kv_size': None, 'speculative': False, 'prefill_chunk_tokens': self.prefill_chunk_tokens,
            'eos_token_ids': self.eos, 'eos_source': 'pinned generation_config.json',
            'loader_default_eos_token_ids': initial_eos,
            'parameter_bytes': sum(p.nbytes for _, p in parameters),
            'chat_template_sha256': hashlib.sha256(self.tokenizer.chat_template.encode()).hexdigest(),
            'backend_source_sha256': self.source_sha256, 'python': platform.python_version(),
            'versions': {p: importlib.metadata.version(p) for p in
                         ['cs230-multilingual-spiral', 'mlx', 'mlx-metal', 'mlx-lm', 'transformers', 'huggingface-hub']}}
        self.emit({'event': 'model_loaded', 'load_seconds': time.monotonic() - started,
                   'model': config.model, 'revision': config.revision, 'device': self.device, 'dtype': 'bfloat16'})

    def memory(self):
        import mlx.core as mx
        return {'mlx_active_bytes': mx.get_active_memory(), 'mlx_cache_bytes': mx.get_cache_memory(),
                'mlx_peak_bytes': mx.get_peak_memory()}

    def generate(self, messages, max_tokens, seed):
        import mlx.core as mx
        from mlx_lm import stream_generate
        from mlx_lm.sample_utils import make_sampler
        if max_tokens < 1:
            raise ValueError('Positive output cap required')
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False,
                    add_generation_prompt=True, enable_thinking=False)
        inputs = self.tokenizer.encode(prompt, add_special_tokens=True)
        n = len(inputs)
        if n + max_tokens > self.context:
            raise ValueError(f'Context overflow: {n} input + {max_tokens} output > {self.context}; no silent truncation')
        mx.random.seed(seed)
        mx.reset_peak_memory()
        started = time.monotonic()
        self.emit({'event': 'generation_started', 'seed': seed, 'input_tokens': n, 'output_cap': max_tokens})
        observer = GenerationProgress(n, seed, self.emit)
        ids, first, last_prefill = [], None, started

        def prefill(done, total):
            nonlocal last_prefill
            now = time.monotonic()
            if now - last_prefill >= 30 or done == total:
                self.emit({'event': 'prefill_progress', 'seed': seed, 'prefilled_tokens': done,
                           'total_prefix_tokens': total, 'elapsed_seconds': now - started})
                last_prefill = now

        def float32_logits(tokens, logits):
            return logits.astype(mx.float32)

        try:
            for response in stream_generate(self.model, self.tokenizer, prompt=inputs,
                    max_tokens=max_tokens, sampler=make_sampler(temp=1., top_p=1., top_k=0, min_p=0.),
                    logits_processors=[float32_logits], max_kv_size=None, kv_bits=None,
                    prefill_step_size=self.prefill_chunk_tokens, prompt_progress_callback=prefill):
                if first is None:
                    first = time.monotonic()
                append_stream_token(ids, response, max_tokens)
                observer.observe(ids)
        except BaseException as error:
            self.emit({'event': 'generation_interrupted', 'seed': seed, 'error': repr(error),
                       'generated_tokens': len(ids), 'partial_generated_token_ids': ids,
                       'elapsed_seconds': time.monotonic() - started})
            raise
        if not ids or response.generation_tokens != len(ids):
            raise ValueError('Native generation returned inconsistent token accounting')
        if any(t in self.eos for t in ids[:-1]) or ((ids[-1] in self.eos) != (response.finish_reason == 'stop')):
            raise ValueError('Native generation violated the pinned EOS rule')
        elapsed = time.monotonic() - started
        self.emit({'event': 'generation_complete', 'seed': seed, 'generated_tokens': len(ids),
                   'elapsed_seconds': elapsed})
        return {'text': self.tokenizer.decode(ids, skip_special_tokens=True),
                'generated_token_ids': ids, 'generated_tokens': len(ids), 'input_tokens': n,
                'input_token_sha256': hashlib.sha256(json.dumps(inputs, separators=(',', ':')).encode()).hexdigest(),
                'finish_reason': 'eos' if ids[-1] in self.eos else 'length',
                'elapsed_seconds': elapsed, 'first_token_seconds': first - started,
                'prompt_tokens_per_second': response.prompt_tps,
                'decode_tokens_per_second': response.generation_tps,
                'peak_mlx_bytes': response.peak_memory * 1e9, 'seed': seed, 'mock': False,
                'runtime': {'prefill_chunk_tokens': self.prefill_chunk_tokens, 'backend_source_sha256': self.source_sha256}}
