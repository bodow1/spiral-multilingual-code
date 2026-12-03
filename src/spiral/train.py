"""One frozen-policy batch trainer with explicit, validated run configuration."""
import hashlib
import itertools
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import time

from .config import TrainConfig
from .data import digest, prepared_split
from .evaluate import judge
from .experiment import languages
from .objective import advantages, completion_log_probs, length_gate, sample_subsets, tokenwise_is_loss
from .prompts import aggregate_prompt, prompt_hashes, search_prompt
from .backend import fused_cuda_attention


class ProblemSampler:
    """Deterministic shuffled passes; repeat when duration counts accepted exposure."""
    def __init__(self, size, epochs, seed, repeat=False):
        if min(size, epochs) < 1:
            raise ValueError('Nonempty dataset and positive epochs required')
        self.size, self.epochs = size, epochs
        self.repeat = repeat
        self.rng = random.Random(seed)
        self.epoch, self.cursor, self.consumed = 0, 0, 0
        self.order = list(range(size))
        self.rng.shuffle(self.order)

    def next(self):
        if self.cursor == self.size:
            self.epoch += 1
            self.cursor = 0
            if self.repeat or self.epoch < self.epochs:
                self.rng.shuffle(self.order)
        if not self.repeat and self.epoch >= self.epochs:
            return None
        index = self.order[self.cursor]
        self.cursor += 1
        self.consumed += 1
        return index

    def state_dict(self):
        return dict(size=self.size, epochs=self.epochs, repeat=self.repeat, epoch=self.epoch,
                    cursor=self.cursor, consumed=self.consumed, order=self.order[:], rng=self.rng.getstate())

    def load_state_dict(self, state):
        if (state['size'], state['epochs'], state['repeat']) != (self.size, self.epochs, self.repeat):
            raise ValueError('Sampler dataset or epoch count changed')
        self.epoch, self.cursor, self.consumed = state['epoch'], state['cursor'], state['consumed']
        self.order = state['order'][:]
        self.rng.setstate(state['rng'])


class SamplingLogProbs:
    """Record only sampled-token logprobs, without retaining full vocabulary histories.

    Runs after the generation score processors. Training forces temperature 1
    and disables top-k/top-p/min-p filtering. Includes the final sampled EOS.
    """
    def __init__(self, progress=None):
        self.previous = None
        self.selected = []
        self.progress = progress

    def __call__(self, input_ids, scores):
        import torch
        if self.previous is not None:
            self.selected.append(self.previous.gather(1,input_ids[:,-1:]).squeeze(1).detach().cpu())
        self.previous = torch.log_softmax(scores.float(), dim=-1).detach()
        if self.progress:
            self.progress(input_ids)
        return scores

    def finish(self, output_ids):
        import torch
        if self.previous is None:
            raise ValueError('No sampling scores recorded')
        self.selected.append(self.previous.gather(1,output_ids[:,-1:]).squeeze(1).detach().cpu())
        self.previous = None
        return torch.stack(self.selected,dim=1)


def completion_rows(ids, sampling_log_probs, prompt_length, eos_ids):
    """Remove only post-EOS batch padding; retain the sampled EOS likelihood."""
    if ids.ndim!=2 or sampling_log_probs.shape!=ids[:,prompt_length:].shape:
        raise ValueError('Batched sampling likelihoods must align with completion tokens')
    rows=[]
    for i in range(ids.shape[0]):
        tokens=ids[i,prompt_length:].tolist()
        end=next((j+1 for j,t in enumerate(tokens) if t in eos_ids),len(tokens))
        rows.append((ids[i:i+1,:prompt_length+end],sampling_log_probs[i:i+1,:end]))
    return rows


def rng_state():
    import torch
    state=dict(python_rng=random.getstate(),torch_rng=torch.get_rng_state())
    if torch.backends.mps.is_available():state['mps_rng']=torch.mps.get_rng_state()
    if torch.cuda.is_available():state['cuda_rng']=torch.cuda.get_rng_state_all()
    return state


def restore_rng(state):
    import torch
    random.setstate(state['python_rng']);torch.set_rng_state(state['torch_rng'])
    if 'mps_rng' in state and torch.backends.mps.is_available():torch.mps.set_rng_state(state['mps_rng'])
    if 'cuda_rng' in state and torch.cuda.is_available():torch.cuda.set_rng_state_all(state['cuda_rng'])


def rollout_cache(path, identity, generate):
    """Resume a frozen-policy batch without repeating successful GPU generations.

    Cached sampling state advances RNG exactly as the original completed call.
    Only this run's own tensor checkpoints may be loaded.
    """
    import torch
    path=Path(path)
    if path.exists():
        payload=torch.load(path,map_location='cpu',weights_only=True)
        if payload['identity']!=identity:raise ValueError('Frozen rollout cache identity changed')
        restore_rng(payload['rng'])
        return payload['samples'],True
    samples=generate()
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp')
    torch.save(dict(identity=identity,samples=samples,rng=rng_state()),temp)
    temp.replace(path)
    return samples,False


def collect_batch(sampler, rollout, record, config, rollout_many=None, cohort_size=1):
    """Never touches optimizer/policy weights; accepts only post-gate nonzero problems."""
    if type(cohort_size) is not int or cohort_size<1:
        raise ValueError('Positive rollout cohort size required')
    cap=getattr(config,'max_attempted_problems',None)
    if cap is not None and sampler.consumed>cap:
        raise ValueError('Sampler already exceeds the immutable attempted-problem cap')
    accepted = []
    totals = dict(attempted=0, accepted=0, rejected=0, search_tokens=0, aggregation_tokens=0,
                  input_tokens=0, rejected_output_tokens=0, rejected_input_tokens=0,
                  accepted_search_tokens=0, accepted_aggregation_tokens=0,
                  rejected_search_tokens=0, rejected_aggregation_tokens=0,
                  generated_problems=0,unused_prefetch_problems=0,unused_prefetch_search_tokens=0,
                  unused_prefetch_aggregation_tokens=0,unused_prefetch_input_tokens=0)
    while len(accepted) < config.batch_size:
        if cap is not None and sampler.consumed==cap:
            return accepted, totals, 'attempt_budget_exhausted'
        if totals['attempted'] >= config.max_attempts_per_batch:
            return accepted, totals, 'attempt_limit'
        indices,states=[],[]
        count=min(cohort_size,config.max_attempts_per_batch-totals['attempted'])
        if cap is not None:count=min(count,cap-sampler.consumed)
        for _ in range(count):
            index=sampler.next()
            if index is None:break
            indices.append(index);states.append(sampler.state_dict())
        if not indices:
            return accepted, totals, 'dataset_exhausted'
        problems=rollout_many(indices,states) if rollout_many else [rollout(i) for i in indices]
        if len(problems)!=len(indices):raise ValueError('Rollout cohort lost a problem')
        for problem,state in zip(problems,states):
            totals['generated_problems']+=1
            for name in ('search_tokens','aggregation_tokens','input_tokens'):totals[name]+=problem[name]
            used=len(accepted)<config.batch_size
            has_signal=any(adv!=0 for _,adv in problem['pairs'])
            problem.update(accepted=used and has_signal,unused_prefetch=not used)
            if not used:
                totals['unused_prefetch_problems']+=1
                for name in ('search_tokens','aggregation_tokens','input_tokens'):
                    totals['unused_prefetch_'+name]+=problem[name]
            else:
                totals['attempted']+=1
                totals['accepted' if has_signal else 'rejected']+=1
                for stage in ('search','aggregation'):
                    totals[f'{"accepted" if has_signal else "rejected"}_{stage}_tokens']+=problem[f'{stage}_tokens']
                if has_signal:accepted.append(problem)
                else:
                    totals['rejected_output_tokens']+=problem['search_tokens']+problem['aggregation_tokens']
                    totals['rejected_input_tokens']+=problem['input_tokens']
                consumed_state=state
            record(state['consumed'],problem)
        sampler.load_state_dict(consumed_state)
    return accepted, totals, 'full'


def assemble_problem(row,traces,groups,subsets,orders,config):
    """One shared grading/credit/length policy for every rollout runtime."""
    judgments=[[judge(s['text'],row.get('answer'),row.get('solution',''),config.verifier)
                for s in group] for group in groups]
    if any(j['correct'] is None for group in judgments for j in group):
        raise ValueError('Unknown reward; frozen rollout cache preserves the unscorable attempt')
    rewards=[[int(j['correct']) for j in group] for group in judgments]
    sa,aa,values=advantages(config.n_search,subsets,rewards)
    raw=list(zip(traces,sa))+[(s,a) for group,advs in zip(groups,aa) for s,a in zip(group,advs)]
    pairs=[(s,length_gate(a,s['tokens'],config.target_search_length if s['role']=='search'
             else config.target_aggregate_length,config.length_equality)) for s,a in raw]
    return dict(id=row['id'],pairs=pairs,raw_advantages=[a for _,a in raw],samples=[s for s,_ in raw],
        set_values=values,subsets=subsets,presentation_orders=orders,judgments=judgments,
        search_tokens=sum(s['tokens'] for s in traces),
        aggregation_tokens=sum(s['tokens'] for g in groups for s in g),
        input_tokens=sum(s['prompt_length'] for s,_ in raw))


def update_batch(policy, optimizer, problems, recompute, observe=None, before_step=None):
    """Sum both roles and all completion tokens; average accepted problems once."""
    import torch
    if not problems or any(not any(a != 0 for _, a in p['pairs']) for p in problems):
        raise ValueError('Update requires nonzero-signal accepted problems')
    params = [p for p in policy.parameters() if p.requires_grad]
    before = [p.detach().cpu().clone() for p in params]
    optimizer.zero_grad(set_to_none=True)
    policy.train()
    loss_sum, update_tokens, update_sequence_tokens, active_trajectories = 0.0, 0, 0, 0
    forward_stream_seconds,backward_stream_seconds=0.,0.
    cuda_device=params[0].device if params and params[0].is_cuda else None
    active_by_role = {}
    for problem in problems:
        for sample, adv in problem['pairs']:
            if adv == 0:
                continue
            if cuda_device is not None:
                start_forward,end_forward,end_backward=[torch.cuda.Event(enable_timing=True) for _ in range(3)]
                start_forward.record()
            lp = recompute(sample)
            loss = tokenwise_is_loss(lp, sample['sampling_log_probs'], adv)
            if cuda_device is not None:end_forward.record()
            (loss / len(problems)).backward()
            if cuda_device is not None:end_backward.record()
            loss_sum += float(loss.detach())
            if cuda_device is not None:
                forward_stream_seconds+=start_forward.elapsed_time(end_forward)/1000
                backward_stream_seconds+=end_forward.elapsed_time(end_backward)/1000
            update_tokens += lp.numel()
            update_sequence_tokens += sample['ids'].numel()
            active_trajectories += 1
            role = sample.get('role', 'unknown')
            active_by_role[role] = active_by_role.get(role, 0) + 1
            if observe:
                observe(dict(event='trajectory_backward_complete',active_trajectories=active_trajectories,
                             role=role,completion_tokens=lp.numel()))
    if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in params):
        raise FloatingPointError('Nonfinite gradients; optimizer not stepped')
    norm = math.sqrt(sum(float(p.grad.detach().float().square().sum()) for p in params if p.grad is not None))
    if not norm > 0 or not math.isfinite(norm):
        raise FloatingPointError('Accepted batch has no finite nonzero gradient')
    if before_step:before_step()
    optimizer_started=time.monotonic();optimizer.step()
    if cuda_device is not None:torch.cuda.synchronize(cuda_device)
    optimizer_seconds=time.monotonic()-optimizer_started
    policy.eval()
    changed = any(not torch.equal(a, p.detach().cpu()) for a, p in zip(before, params))
    if not changed:
        raise RuntimeError('Optimizer failed to change trainable weights')
    return dict(loss_sum=loss_sum, loss_denominator_problems=len(problems),
                normalized_loss=loss_sum / len(problems), gradient_l2_norm=norm,
                update_completion_tokens=update_tokens, active_trajectories=active_trajectories,
                update_sequence_tokens=update_sequence_tokens,
                update_prompt_tokens=update_sequence_tokens - update_tokens,
                weights_changed=changed, active_trajectories_by_role=active_by_role,
                forward_scoring_cuda_stream_seconds=forward_stream_seconds if cuda_device is not None else None,
                backward_cuda_stream_seconds=backward_stream_seconds if cuda_device is not None else None,
                optimizer_wall_seconds=optimizer_seconds,
                stream_timing_scope='CUDA event elapsed including host gaps, not summed kernel busy time')


def save_checkpoint(path, policy, optimizer, sampler, updates, contract, totals, metrics=None):
    import torch
    path = Path(path)
    path.mkdir(parents=True, exist_ok=False)
    started=time.monotonic()
    policy.save_pretrained(path / 'adapter')
    adapter_seconds=time.monotonic()-started
    state_started=time.monotonic()
    state = dict(optimizer=optimizer.state_dict(), sampler=sampler.state_dict(), updates=updates,
                 contract=contract, totals=totals, **rng_state())
    torch.save(state, path / 'state.pt')
    if metrics is not None:
        metrics.update(adapter_export_seconds=adapter_seconds,
            optimizer_rng_checkpoint_seconds=time.monotonic()-state_started)
        (path / 'metrics.json').write_text(json.dumps(metrics, indent=2))
    (path / 'COMPLETE').write_text(str(updates))


def restore_checkpoint(path, optimizer, sampler, contract):
    import torch
    path = Path(path)
    if not (path / 'COMPLETE').is_file():
        raise ValueError('Incomplete checkpoint')
    state = torch.load(path / 'state.pt', map_location='cpu', weights_only=True)
    if state['contract'] != contract:
        raise ValueError('Checkpoint code/config/data/environment contract differs')
    optimizer.load_state_dict(state['optimizer'])
    sampler.load_state_dict(state['sampler'])
    restore_rng(state)
    return state['updates'], state['totals']


def source_hashes():
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(__file__).parent.glob('*.py'))}


def training_plan(config, rows):
    nominal_problems = config.epochs * len(rows)
    cap=getattr(config,'max_attempted_problems',None)
    if cap is not None and cap>nominal_problems:
        raise ValueError('Attempted-problem cap exceeds the complete configured source passes')
    if config.epoch_definition == 'accepted_passes':
        full_updates = nominal_problems // config.batch_size
        if full_updates < 1:
            raise ValueError('Accepted-epoch budget must contain a full effective batch')
        target = min(full_updates, config.max_updates) if config.max_updates else full_updates
    else:
        target = config.max_updates
    return dict(epoch_definition=config.epoch_definition, train_n=len(rows),
                nominal_epoch_problems=nominal_problems, target_updates=target,
                target_updated_problems=target * config.batch_size if target is not None else None,
                target_attempted_problems=(cap if cap is not None else nominal_problems)
                    if config.epoch_definition=='attempted_passes' else None,
                unused_full_batch_tail=(nominal_problems % config.batch_size
                                        if config.epoch_definition=='accepted_passes' else None),
                output_token_ceiling_per_attempt=config.token_ceiling_per_attempt)


def completed_attempt_budget(out, checkpoint, contract):
    """Validate a completed capped run before loading a model or starting actors.

    An unapplied tail is represented by the terminal summary and frozen caches;
    the last optimizer checkpoint remains immutable and may precede that tail.
    """
    import torch
    path=Path(out)/'summary.json'
    if not path.is_file():return None
    summary=json.loads(path.read_text())
    if summary.get('status')!='attempt_budget_exhausted':return None
    cap=contract['config'].get('max_attempted_problems')
    state=torch.load(Path(checkpoint)/'state.pt',map_location='cpu',weights_only=True)
    totals=summary.get('totals',{});saved=state['totals']
    updates=summary.get('updates');batch=contract['config']['batch_size']
    if (cap is None or summary.get('contract_sha256')!=digest(contract)
            or summary.get('matched_target_complete') is not True
            or summary.get('training_plan')!=contract['training_plan']
            or summary.get('sampler_consumed')!=cap or totals.get('attempted')!=cap
            or state['contract']!=contract or state['updates']!=updates
            or int((Path(checkpoint)/'COMPLETE').read_text())!=updates
            or saved['attempted']!=state['sampler']['consumed']
            or state['sampler']['consumed']>cap
            or totals.get('accepted',-1)+totals.get('rejected',-1)!=cap
            or totals.get('updated_problems')!=updates*batch
            or not 0<=totals.get('accepted',-1)-totals.get('updated_problems',0)<batch
            or summary.get('unapplied_accepted_problems')!=totals['accepted']-totals['updated_problems']
            or set(totals)!=set(saved) or any(totals[key]<saved[key] for key in saved)):
        raise ValueError('Completed attempted-budget summary/checkpoint accounting differs')
    return summary


def rollout_sampling_policy(batch_invariant=True):
    """Runtime identity only; experimental kernels never change the IS guards."""
    if type(batch_invariant) is not bool:
        raise ValueError('Rollout batch invariance must be boolean')
    policy=dict(batch_invariant=batch_invariant)
    if not batch_invariant:
        policy.update(experimental_runtime='noninvariant_full_precision_v1',
            validation_status='requires bounded real update and strict resume; profiling is not training acceptance',
            precision_policy='cuBLASLt; FP16/BF16 reduced-precision reductions disabled in every GPU worker',
            sampling_validation='finite aligned actual q; same-prefix replay diagnostic only; unchanged per-sample and pooled learner ESS guards; no exact replay guarantee')
    return policy


def run(config_path, data_path, out, device='auto', resume=False, pause_after_updates=None, generation_batch_size=1,
        rollout_backend='auto',rollout_python=None,rollout_cohort_size=8,rollout_max_seqs=32,
        rollout_actors=1,rollout_tp=1,rollout_prefill_tokens=8192,
        rollout_aggregation_wave_policy=None,rollout_aggregation_wave_tokens=None,
        learner_cpu_residency=False,rollout_memory_fraction=.6,rollout_batch_invariant=True):
    invocation_started=time.monotonic()
    config = TrainConfig.load(config_path)
    config.validate()
    sampling_runtime=rollout_sampling_policy(rollout_batch_invariant)
    if type(learner_cpu_residency) is not bool or not 0<rollout_memory_fraction<1:
        raise ValueError('Invalid learner residency or actor memory fraction')
    if learner_cpu_residency and (rollout_actors!=1 or rollout_tp!=1):
        raise ValueError('Learner CPU residency currently supports one same-GPU actor with TP1')
    if rollout_aggregation_wave_policy not in (None,'conservative','shared_prefix_estimate'):
        raise ValueError('Unknown aggregation wave policy')
    if rollout_aggregation_wave_tokens is not None and (rollout_aggregation_wave_policy is None or
            type(rollout_aggregation_wave_tokens) is not int or rollout_aggregation_wave_tokens<1):
        raise ValueError('Positive wave token ceiling requires an explicit wave policy')
    if pause_after_updates is not None and (type(pause_after_updates) is not int or pause_after_updates < 1):
        raise ValueError('Operational pause interval must be a positive update count')
    if type(generation_batch_size) is not int or generation_batch_size < 1:
        raise ValueError('Generation batch size must be a positive integer')
    if rollout_backend not in ('auto','vllm','transformers') or min(
            rollout_cohort_size,rollout_max_seqs,rollout_actors,rollout_tp,rollout_prefill_tokens)<1:
        raise ValueError('Invalid rollout runtime or cohort capacity')
    data_path, out = Path(data_path), Path(out)
    rows = prepared_split(config, data_path, {'train'})
    plan = training_plan(config, rows)
    if out.exists() and any(out.iterdir()) and not resume:
        raise ValueError('Output exists; use a fresh directory or explicit resume')
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, LogitsProcessorList, set_seed
    from peft import LoraConfig, get_peft_model, PeftModel
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    if device == 'mps' and not torch.backends.mps.is_available():
        raise ValueError('MPS unavailable in this execution context')
    if device == 'mps' and config.dtype != 'float32':
        raise ValueError('MPS training currently requires explicit float32')
    native=rollout_backend=='vllm' or (rollout_backend=='auto' and device=='cuda')
    if (rollout_aggregation_wave_policy is not None or learner_cpu_residency or
            rollout_memory_fraction!=.6 or not rollout_batch_invariant) and not native:
        raise ValueError('Requested native rollout runtime requires the native rollout backend')
    runtime=dict(backend='transformers',generation_batch_size=generation_batch_size)
    execution=None
    from .execution import execution_context_declared, require_execution_context
    if device=='cuda' and (native or execution_context_declared()):
        execution=require_execution_context()
    if native:
        if device!='cuda' or config.dtype!='bfloat16':
            raise ValueError('Native rollouts require CUDA BF16')
        from .actor import actor_versions,resolve_actor_python
        from .numerics import IMPORTANCE_GUARD
        rollout_python=resolve_actor_python(rollout_python)
        runtime=dict(backend='vllm_private_process',python=str(Path(rollout_python).absolute()),
                     cohort_size=rollout_cohort_size,max_seqs=rollout_max_seqs,memory_fraction=rollout_memory_fraction,
                     replicas=rollout_actors,tensor_parallel_size=rollout_tp,prefill_tokens=rollout_prefill_tokens,
                     aggregation_wave_policy=rollout_aggregation_wave_policy,aggregation_wave_tokens=rollout_aggregation_wave_tokens,
                     versions=actor_versions(rollout_python),learner_compute='CUDA BF16 autocast; FP32 adapter/optimizer',
                     seed_policy='sha256(seed,update,attempt,role,slot); condition excluded',
                     numeric_gate=IMPORTANCE_GUARD.copy(),**sampling_runtime)
        if learner_cpu_residency:
            runtime['learner_residency']='blocking_shared_storage_cpu_offload_v1'
    cuda_attention = fused_cuda_attention(device, config.attention)
    set_seed(config.seed)
    contract = dict(schema_version=4, config=config.to_dict(), data_hash=digest(rows), device=device,
                    training_plan=plan,
                    cuda_attention_policy=cuda_attention,
                    generation_batch_size=generation_batch_size,
                    rollout_runtime=runtime,
                    code_sha256=source_hashes(), prompt_sha256=prompt_hashes(),
                    objective='tokenwise_unclipped_IS_token_sum_problem_mean',
                    sampling={'temperature': 1.0, 'top_p': 1.0, 'top_k': 0, 'min_p': None,
                              'thinking': False, 'dropout': 0.0, 'eos_in_loss': True,
                              'prompt_in_loss': False, 'truncated_completions': 'retain'},
                    optimizer_policy={'name': 'AdamW', 'schedule': 'constant', 'gradient_clip': None,
                                      'provenance': 'adaptation; historical author settings unknown'},
                    versions={p: importlib.metadata.version(p) for p in ('cs230-multilingual-spiral', 'torch', 'transformers', 'peft', 'math-verify', 'sympy', 'huggingface-hub')})
    if resume and json.loads((out / 'config.json').read_text()) != contract:
        raise ValueError('Resume contract changed')
    checkpoints = sorted(out.glob('checkpoint-*/COMPLETE')) if resume else []
    checkpoint = checkpoints[-1].parent if checkpoints else None
    if resume and checkpoint is None:
        raise ValueError('No compatible complete checkpoint found')
    if resume and config.max_attempted_problems is not None:
        completed=completed_attempt_budget(out,checkpoint,contract)
        if completed is not None:return completed
    tokenizer = AutoTokenizer.from_pretrained(config.model, revision=config.revision, trust_remote_code=False)
    base = AutoModelForCausalLM.from_pretrained(config.model, revision=config.revision,
            torch_dtype=getattr(torch, config.dtype), attn_implementation=config.attention, trust_remote_code=False).to(device)
    if checkpoint:
        policy = PeftModel.from_pretrained(base, checkpoint / 'adapter', is_trainable=True)
    else:
        policy = get_peft_model(base, LoraConfig(r=config.lora_rank, lora_alpha=config.lora_alpha,
                target_modules=config.lora_targets, lora_dropout=0., task_type='CAUSAL_LM'))
    for module in policy.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.
        if hasattr(module, 'attention_dropout'):
            module.attention_dropout = 0.
    policy.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    policy.enable_input_require_grads()
    policy.eval()
    params = [p for p in policy.parameters() if p.requires_grad]
    trainable=[(name,p) for name,p in policy.named_parameters() if p.requires_grad]
    if not trainable or any('lora_' not in name for name,_ in trainable):
        raise ValueError('Only the configured LoRA adapter may receive optimizer updates')
    optimizer = torch.optim.AdamW(params, lr=config.lr, betas=tuple(config.adam_betas),
                                 eps=config.adam_epsilon, weight_decay=config.weight_decay)
    sampler = ProblemSampler(len(rows), config.epochs, config.seed,
                             repeat=config.epoch_definition == 'accepted_passes')
    updates, totals = 0, dict(attempted=0, accepted=0, rejected=0, updated_problems=0, search_tokens=0,
                aggregation_tokens=0, input_tokens=0, rejected_output_tokens=0, rejected_input_tokens=0,
                accepted_search_tokens=0, accepted_aggregation_tokens=0,
                rejected_search_tokens=0, rejected_aggregation_tokens=0,
                generated_problems=0,unused_prefetch_problems=0,unused_prefetch_search_tokens=0,
                unused_prefetch_aggregation_tokens=0,unused_prefetch_input_tokens=0,
                update_completion_tokens=0, update_sequence_tokens=0, update_prompt_tokens=0)
    if checkpoint:
        updates, totals = restore_checkpoint(checkpoint, optimizer, sampler, contract)
    if config.max_attempted_problems is not None and (totals['attempted']!=sampler.consumed or
            sampler.consumed>config.max_attempted_problems):
        raise ValueError('Checkpoint attempted accounting differs from sampler or cap')
    invocation_start = updates
    out.mkdir(parents=True, exist_ok=True)
    (out / 'config.json').write_text(json.dumps(contract, indent=2))
    (out/'parameter-audit.json').write_text(json.dumps(dict(
        trainable_parameters=sum(p.numel() for _,p in trainable),
        frozen_parameters=sum(p.numel() for p in policy.parameters() if not p.requires_grad),
        trainable_names=[name for name,_ in trainable],
        trainable_dtypes=sorted({str(p.dtype) for _,p in trainable})),indent=2))
    (out / 'attempts').mkdir(exist_ok=True)
    if not checkpoint:
        save_checkpoint(out/'checkpoint-000000',policy,optimizer,sampler,0,contract,totals)
    eos = policy.generation_config.eos_token_id
    eos_ids = eos if isinstance(eos, list) else [eos]
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    rng = random
    langs = languages(config.condition, config.n_search)
    invocation_id = str(time.time_ns())
    sample_number = 0

    def event(payload):
        payload.update(invocation_id=invocation_id, unix_seconds=time.time(),
                       update=updates, attempt=sampler.consumed)
        with (out / 'generation-events.jsonl').open('a') as stream:
            stream.write(json.dumps(payload) + '\n')

    if execution:event(dict(event='execution_context',**execution.as_dict()))

    def sample_uncached(messages, cap, role, count, first_sample):
        if execution:execution.check_deadline()
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        inputs = tokenizer(prompt, return_tensors='pt').to(device)
        inputs = {k:v.repeat(count,1) for k,v in inputs.items()}
        n = inputs['input_ids'].shape[1]
        if n + cap > policy.config.max_position_embeddings:
            raise ValueError('Context overflow; evidence is never silently truncated')
        started = time.monotonic()
        last_heartbeat = started

        def progress(ids):
            nonlocal last_heartbeat
            now = time.monotonic()
            if now - last_heartbeat >= 30:
                if execution:execution.check_deadline()
                tokens = ids[:, n:].tolist()
                event(dict(event='generation_progress', sample=first_sample, role=role,batch_size=count,
                           generated_tokens_per_row=[len(t) for t in tokens], partial_generated_token_ids=tokens,
                           elapsed_seconds=now-started))
                last_heartbeat = now

        recorder = SamplingLogProbs(progress)
        event(dict(event='generation_started', sample=first_sample, role=role,batch_size=count,
                   input_tokens_per_row=n, output_cap=cap, prompt_sha256=digest(messages)))
        with torch.no_grad():
            ids = policy.generate(**inputs, max_new_tokens=cap, do_sample=True, temperature=1.,
                top_p=1., top_k=0, min_p=None, typical_p=1., repetition_penalty=1.,
                no_repeat_ngram_size=0, min_new_tokens=0, min_length=0,
                forced_bos_token_id=None, forced_eos_token_id=None,
                suppress_tokens=None, begin_suppress_tokens=None,
                logits_processor=LogitsProcessorList([recorder]), eos_token_id=eos, pad_token_id=pad, use_cache=True)
        old = recorder.finish(ids)
        if old.shape != ids[:,n:].shape:
            raise RuntimeError('Sampling likelihood alignment failed')
        elapsed=time.monotonic()-started
        samples=[]
        for row_ids,row_old in completion_rows(ids,old,n,eos_ids):
            generated=row_ids[0,n:].tolist()
            samples.append(dict(ids=row_ids.cpu(),sampling_log_probs=row_old,
                prompt_length=n,role=role,text=tokenizer.decode(generated,skip_special_tokens=True),messages=messages,
                generated_token_ids=generated,tokens=len(generated),finish_reason='eos' if generated[-1] in eos_ids else 'length',
                generation_seconds=elapsed/count,generation_batch_size=count,generation_batch_wall_seconds=elapsed))
        event(dict(event='generation_complete', sample=first_sample, role=role,batch_size=count,
                   generated_tokens=sum(s['tokens'] for s in samples),
                   generated_tokens_per_row=[s['tokens'] for s in samples],elapsed_seconds=elapsed))
        return samples

    def sample(messages,cap,role,count):
        nonlocal sample_number
        first_sample=sample_number+1;sample_number+=count
        path=out/'frozen-rollouts'/f'update-{updates:06d}'/f'attempt-{sampler.consumed:08d}'/f'call-{first_sample:03d}.pt'
        identity=dict(contract_sha256=digest(contract),update=updates,attempt=sampler.consumed,
                      first_sample=first_sample,messages=messages,cap=cap,role=role,count=count)
        samples,reused=rollout_cache(path,identity,lambda:sample_uncached(messages,cap,role,count,first_sample))
        if reused:
            event(dict(event='generation_reused',sample=first_sample,role=role,batch_size=count,
                       generated_tokens=sum(s['tokens'] for s in samples)))
        return samples

    def repeated_samples(messages,cap,role,count):
        samples=[]
        for start in range(0,count,generation_batch_size):
            samples.extend(sample(messages,cap,role,min(generation_batch_size,count-start)))
        return samples

    def rollout(index):
        nonlocal sample_number
        sample_number=0
        row = rows[index]
        if len(tokenizer.encode(row['question'], add_special_tokens=False)) > config.max_question_tokens:
            raise ValueError('Problem exceeds declared raw-question limit; filtering must be explicit')
        traces=[]
        for lang,group in itertools.groupby(langs):
            traces.extend(repeated_samples(search_prompt(row['question'],lang),config.search_tokens,'search',len(list(group))))
        subsets = sample_subsets(config.n_search, config.n_subsets, config.subset_size, rng)
        groups, orders = [], []
        for subset in subsets:
            order = list(subset)
            if config.subset_order == 'shuffle':
                rng.shuffle(order)
            orders.append(order)
            group = repeated_samples(aggregate_prompt(row['question'],[traces[i] for i in order]),
                                     config.aggregate_tokens,'aggregate',config.n_aggregate)
            groups.append(group)
        return assemble_problem(row,traces,groups,subsets,orders,config)

    def record(number, problem):
        payload = {k: v for k, v in problem.items() if k not in ('pairs', 'samples')}
        payload['advantages'] = [a for _, a in problem['pairs']]
        payload['samples'] = [{**{k: v for k, v in s.items() if k not in ('ids', 'sampling_log_probs')},
                               'sampling_log_probs': s['sampling_log_probs'].tolist()}
                              for s in problem['samples']]
        directory=out/'attempts'/f'update-{updates:06d}';directory.mkdir(exist_ok=True)
        (directory/f'{number:08d}.json').write_text(json.dumps(payload, ensure_ascii=False))

    importance_audits=[]

    def recompute(sample):
        if execution:execution.check_deadline()
        from contextlib import nullcontext
        ids = sample['ids'].to(device)
        count=ids.shape[1]-sample['prompt_length']
        with torch.autocast('cuda',dtype=torch.bfloat16) if native else nullcontext():
            logits=policy(input_ids=ids,use_cache=False,logits_to_keep=count+1).logits
        lp=completion_log_probs(logits,ids[:,-count-1:],1)
        if native:
            from .numerics import audit_importance
            audit=audit_importance(lp.detach(),sample['sampling_log_probs'])
            importance_audits.append((sample['role'],audit))
            event(dict(event='actor_learner_likelihood_check',role=sample['role'],tokens=count,
                       importance=audit))
            if not audit['passed']:
                raise ValueError('Sampling importance-weight guard failed; no clipping or optimizer update applied')
        return lp

    def before_update_step():
        if native:
            from .numerics import audit_pooled_importance
            pooled=audit_pooled_importance([audit for _,audit in importance_audits])
            by_role={role:audit_pooled_importance([audit for observed_role,audit in importance_audits if observed_role==role])
                     for role in sorted({role for role,_ in importance_audits})}
            event(dict(event='pooled_actor_learner_likelihood_check',importance=pooled,by_role=by_role))
            if not pooled['passed']:
                raise ValueError('Pooled sampling importance ESS guard failed; optimizer not stepped')
        if execution:execution.check_deadline()

    native_rollouts=None;residency=None
    if learner_cpu_residency:
        from .residency import LearnerResidency
        residency=LearnerResidency(policy,optimizer,device)
    def make_native_rollouts():
        from .native_rollouts import NativeRollouts
        return NativeRollouts(rollout_python,config_path,config,tokenizer,rows,out,contract,event,
            max_seqs=rollout_max_seqs,replicas=rollout_actors,tensor_parallel_size=rollout_tp,
            prefill_tokens=rollout_prefill_tokens,aggregation_wave_policy=rollout_aggregation_wave_policy,
            aggregation_wave_tokens=rollout_aggregation_wave_tokens,memory_fraction=rollout_memory_fraction,
            **({} if rollout_batch_invariant else dict(batch_invariant=False)))
    if native and not residency and (config.max_attempted_problems is None or
            sampler.consumed<config.max_attempted_problems):native_rollouts=make_native_rollouts()
    try:
        status='max_updates'
        while plan['target_updates'] is None or updates<plan['target_updates']:
            if config.max_attempted_problems is not None and sampler.consumed==config.max_attempted_problems:
                status='attempt_budget_exhausted';break
            if execution:execution.check_deadline()
            cp=out/f'checkpoint-{updates+1:06d}'
            if cp.exists():
                raise ValueError('Checkpoint target exists; preserve incomplete output before resume')
            started=time.monotonic()
            if device=='cuda':torch.cuda.reset_peak_memory_stats()
            if native:
                optimizer.zero_grad(set_to_none=True)
                reference=None
                if residency:
                    from .native_rollouts import capture_cuda_reference
                    execution.check_deadline()
                    reference=capture_cuda_reference(policy,tokenizer,rows[0],config,
                        out/f'checkpoint-{updates:06d}'/'adapter',updates)
                    event(dict(event='learner_residency',**residency.offload(execution.check_deadline)))
                torch.cuda.empty_cache()
                if native_rollouts is None:
                    execution.check_deadline();native_rollouts=make_native_rollouts()
                execution.check_deadline()
                native_rollouts.begin(updates,out/f'checkpoint-{updates:06d}'/'adapter')
                execution.check_deadline()
                if reference is None:native_rollouts.check_next_token(policy)
                else:native_rollouts.check_next_token(reference=reference)
                del reference
            collection_started=time.monotonic()
            problems,batch_totals,status=collect_batch(sampler,rollout,record,config,
                rollout_many=native_rollouts,cohort_size=rollout_cohort_size if native else 1)
            collection_seconds=time.monotonic()-collection_started
            for name,value in batch_totals.items():totals[name]+=value
            if status!='full':break  # Never apply a partial effective batch.
            if native_rollouts:
                native_rollouts.sleep()
                torch.cuda.empty_cache()
                if residency:
                    event(dict(event='learner_residency',**residency.restore(
                        actor_sleep_acknowledged=True,check_deadline=execution.check_deadline)))
            learner_started=time.monotonic()
            importance_audits.clear()
            metrics=update_batch(policy,optimizer,problems,recompute,observe=event,
                                 before_step=before_update_step)
            metrics.update(collection_seconds=collection_seconds,learner_seconds=time.monotonic()-learner_started,
                aggregate_rollout_output_tokens_per_second=(batch_totals['search_tokens']+
                    batch_totals['aggregation_tokens'])/collection_seconds)
            if device=='cuda':
                metrics.update(cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                               cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved())
            updates+=1;totals['updated_problems']+=len(problems)
            for name in ('update_completion_tokens','update_sequence_tokens','update_prompt_tokens'):
                totals[name]+=metrics[name]
            report=dict(update=updates,elapsed_seconds=time.monotonic()-started,batch=batch_totals,
                        totals=totals.copy(),sampler=sampler.state_dict(),**metrics)
            report['accepted_problems_per_hour_including_validation']=len(problems)*3600/report['elapsed_seconds']
            report['sampler'].pop('rng')
            checkpoint_started=time.monotonic()
            save_checkpoint(cp,policy,optimizer,sampler,updates,contract,totals,report)
            event(dict(event='checkpoint_complete',checkpoint=str(cp),
                       checkpoint_seconds=time.monotonic()-checkpoint_started))
            print(json.dumps(report),flush=True)
            status='max_updates'
            if config.max_attempted_problems is not None and sampler.consumed==config.max_attempted_problems:
                status='attempt_budget_exhausted';break
            if pause_after_updates and updates-invocation_start>=pause_after_updates and (
                    plan['target_updates'] is None or updates<plan['target_updates']):
                status='paused_at_checkpoint';break
        summary=dict(status=status,updates=updates,totals=totals,training_plan=plan,
            matched_target_complete=(updates==plan['target_updates'] if plan['target_updates'] is not None
                                     else (status=='attempt_budget_exhausted' and sampler.consumed==plan['target_attempted_problems']
                                           if config.max_attempted_problems is not None else status=='dataset_exhausted')),
            sampler_consumed=sampler.consumed,partial_batch_policy='discard_without_update',
            unapplied_accepted_problems=totals['accepted']-totals['updated_problems'],
            objective=contract['objective'],profile=config.profile)
        summary['invocation_wall_seconds_including_setup']=time.monotonic()-invocation_started
        if config.max_attempted_problems is not None:
            summary['contract_sha256']=digest(contract)
            temporary=out/'summary.tmp';temporary.write_text(json.dumps(summary,indent=2))
            temporary.replace(out/'summary.json')
        else:(out/'summary.json').write_text(json.dumps(summary,indent=2))
        if status=='attempt_limit':
            raise RuntimeError('Dynamic sampling attempt limit reached; no partial batch updated; inspect summary')
        return summary
    finally:
        if native_rollouts:native_rollouts.close()
