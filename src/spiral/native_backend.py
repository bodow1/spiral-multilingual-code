"""Native inference with the project's original tokenizer and grader interpreter."""
import json
from datetime import datetime, timezone
from pathlib import Path

from .actor import resolve_actor_python
from .actor_group import ActorGroup
from .execution import require_execution_context


def stable_identity(value):
    """Exclude measured publication latency from cache identity, including replicas."""
    if isinstance(value, dict):
        return {key: stable_identity(item) for key, item in value.items()
                if key != 'adapter_publication_seconds'}
    if isinstance(value, list):
        return [stable_identity(item) for item in value]
    return value


class NativeBackend:
    mock=False
    evaluation_cohort_size=8

    def __init__(self,config,config_path,out,device='cuda',adapter=None,inference_dtype=None,
                 progress_path=None,rollout_python=None,max_seqs=32,replicas=1,
                 tensor_parallel_size=1,prefill_tokens=8192,batch_invariant=None,memory_fraction=None):
        if batch_invariant is not None and type(batch_invariant) is not bool:
            raise ValueError('Explicit backend batch invariance must be boolean')
        if memory_fraction is not None and (type(memory_fraction) not in (int,float)
                or not 0 < memory_fraction < 1):
            raise ValueError('Native memory fraction must be finite and strictly between 0 and 1')
        self.execution = require_execution_context()
        if device not in ('auto','cuda'):
            raise ValueError('Native inference requires CUDA')
        if (inference_dtype or config.dtype)!='bfloat16':
            raise ValueError('Native inference retains full BF16 model weights')
        Path(out).mkdir(parents=True,exist_ok=True)
        from transformers import AutoTokenizer
        self.tokenizer=AutoTokenizer.from_pretrained(config.model,revision=config.revision,trust_remote_code=False)
        python=resolve_actor_python(rollout_python)
        self.actor=ActorGroup(python,Path(config_path).resolve(),Path(out)/'actor',max_seqs,
            .8 if memory_fraction is None else memory_fraction,
            replicas=replicas,tensor_parallel_size=tensor_parallel_size,prefill_tokens=prefill_tokens,
            **({} if batch_invariant is None else dict(batch_invariant=batch_invariant)))
        try:
            if adapter:self.actor.load(adapter,0)
            startup=dict(self.actor.provenance,
                rendering_tokenizer_version=__import__('transformers').__version__,
                rendering='original learner tokenizer; exact token IDs sent to native actor',
                grader_interpreter='calling project environment')
            self.provenance=stable_identity(startup)
            with (Path(out)/'backend-startups.jsonl').open('a') as file:
                file.write(json.dumps(dict(time_utc=datetime.now(timezone.utc).isoformat(),
                                           execution_context=self.execution.as_dict(),provenance=startup))+'\n')
        except BaseException:self.actor.close();raise

    def generate_many(self,requests):
        self.execution.check_deadline()
        tokenized=[]
        for messages,cap,seed in requests:
            text=self.tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
            tokenized.append(dict(prompt_token_ids=self.tokenizer(text)['input_ids'],max_tokens=cap,seed=seed))
        results=self.actor.generate(tokenized)
        for result in results:
            result['text']=self.tokenizer.decode(result['generated_token_ids'],skip_special_tokens=True)
        return results

    def generate(self,messages,max_tokens,seed):
        return self.generate_many([(messages,max_tokens,seed)])[0]

    def close(self):self.actor.close()
