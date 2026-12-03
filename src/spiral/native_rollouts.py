"""Continuously batched rollout cohorts; the canonical trainer owns all updates."""
import hashlib
import json
import math
from pathlib import Path
import random
import time

from .actor_group import ActorGroup,assign_requests
from .data import digest
from .experiment import languages
from .objective import sample_subsets
from .prompts import aggregate_prompt,search_prompt


def request_seed(seed,update,attempt,role,slot):
    key=json.dumps([seed,update,attempt,role,slot],separators=(',',':')).encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:4],'big')


def capture_cuda_reference(policy,tokenizer,row,config,adapter,step):
    """Small CPU snapshot of the unchanged CUDA learner before offloading."""
    import torch
    from .vllm_backend import adapter_identity
    if next(policy.parameters()).device.type!='cuda':
        raise ValueError('Residency reference must be computed by the CUDA learner')
    text=tokenizer.apply_chat_template(search_prompt(row['question'],'en'),tokenize=False,
        add_generation_prompt=True,enable_thinking=False)
    prompt=tokenizer(text)['input_ids']
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        ids=torch.tensor([prompt],device=next(policy.parameters()).device)
        logits=policy(input_ids=ids,use_cache=False,logits_to_keep=1).logits[0,-1].float()
        logprobs=torch.log_softmax(logits,-1).cpu()
    return dict(prompt_token_ids=prompt,question_id=row['id'],step=step,
        adapter_content_sha256=adapter_identity(adapter,config),learner_logprobs=logprobs,
        greedy=int(logprobs.argmax()))


def aggregation_wave_plan(requests,provenance,policy,token_budget=None,group_size=4):
    """Deterministic scheduling estimates; vLLM still owns physical KV memory.

    Exact-prompt groups are indivisible. Shared-prefix credit is an explicit
    estimate: simultaneous chunked prefill can temporarily duplicate KV blocks.
    No request, sampling seed, output cap, or scientific batch is changed.
    """
    if policy not in ('conservative','shared_prefix_estimate'):
        raise ValueError('Unknown aggregation wave policy')
    if type(group_size) is not int or group_size<1:raise ValueError('Positive aggregation group size required')
    if token_budget is not None and (type(token_budget) is not int or token_budget<1):
        raise ValueError('Aggregation wave token ceiling must be a positive integer')
    replicas=provenance.get('actor_replicas') or [provenance]
    limits=[]
    for replica in replicas:
        capacity=replica.get('kv_cache_capacity_tokens');block=replica.get('kv_cache_block_size')
        seqs=replica.get('max_num_seqs')
        if any(type(value) is not int or value<1 for value in (capacity,block,seqs)):
            raise ValueError('Aggregation waves require discovered KV capacity, block size, and max_num_seqs')
        if policy=='shared_prefix_estimate' and replica.get('prefix_caching') is not True:
            raise ValueError('Shared-prefix estimate requires enabled native prefix caching')
        budget=(capacity*4//5)//block*block
        if token_budget is not None:budget=min(budget,token_budget//block*block)
        limits.append(dict(capacity_tokens=capacity,block_size=block,max_num_seqs=seqs,budget_tokens=budget))
    groups={}
    for index,request in enumerate(requests):
        if not request['prompt_token_ids'] or type(request['max_tokens']) is not int or request['max_tokens']<1:
            raise ValueError('Wave requests require a nonempty exact prompt and positive full cap')
        groups.setdefault(tuple(request['prompt_token_ids']),[]).append(index)

    def describe(indices):
        selected=[requests[i] for i in indices];assignments=assign_requests(selected,len(limits));costs=[]
        for assigned,limit in zip(assignments,limits):
            block=limit['block_size'];rounded=lambda n:(n+block-1)//block*block
            conservative=sum(rounded(len(selected[i]['prompt_token_ids'])+selected[i]['max_tokens']) for i in assigned)
            shared={}
            for i in assigned:shared.setdefault(tuple(selected[i]['prompt_token_ids']),[]).append(selected[i])
            estimate=sum(rounded(len(prompt))+sum(rounded(r['max_tokens']) for r in members)
                +(len(members)-1)*block*(len(prompt)%block!=0) for prompt,members in shared.items())
            reserved=conservative if policy=='conservative' else min(conservative,estimate)
            costs.append(dict(requests=len(assigned),reserved_tokens=reserved,
                conservative_tokens=conservative,estimated_prefix_credit_tokens=conservative-reserved))
        return dict(indices=indices,replicas=costs)

    def fits(wave):
        return all(cost['reserved_tokens']<=limit['budget_tokens'] and cost['requests']<=limit['max_num_seqs']
                   for cost,limit in zip(wave['replicas'],limits))

    waves=[];current=[]
    siblings=[indices[start:start+group_size] for indices in groups.values()
              for start in range(0,len(indices),group_size)]
    for group in siblings:
        candidate=describe(sorted(current+group))
        if not fits(candidate):
            if current:waves.append(describe(current));current=[]
            candidate=describe(group)
            if not fits(candidate):
                raise ValueError('An indivisible exact-prompt aggregation group exceeds the wave token/sequence ceiling')
        current=sorted(current+group)
    if current:waves.append(describe(current))
    return dict(schema=1,policy=policy,token_ceiling=token_budget,group_size=group_size,capacity_fraction=.8,
        memory_bound='conservative reservation' if policy=='conservative' else 'shared-prefix scheduling estimate; vLLM owns physical allocation',
        limits=limits,waves=waves)


def validate_native_outputs(outputs,requests):
    if len(outputs)!=len(requests):raise ValueError('Native actor lost a request')
    for result,request in zip(outputs,requests):
        prompt=request['prompt_token_ids'];tokens=result['generated_token_ids']
        prompt_hash=hashlib.sha256(json.dumps(prompt,separators=(',',':')).encode()).hexdigest()
        if (result['seed']!=request['seed'] or result['input_tokens']!=len(prompt) or
                result['input_token_sha256']!=prompt_hash):
            raise ValueError('Native response is not aligned with the requested prompt/seed')
        if not tokens or len(tokens)>request['max_tokens'] or len(result['sampling_log_probs'])!=len(tokens):
            raise ValueError('Native response violates full cap or sampled-token alignment')
        if any(type(q) not in (int,float) or not math.isfinite(q) or q>1e-6
               for q in result['sampling_log_probs']):
            raise ValueError('Native response requires finite aligned actual q (sampling log probabilities)')


class NativeRollouts:
    def __init__(self,python,config_path,config,tokenizer,rows,out,contract,event,
                 max_seqs=32,memory_fraction=.6,replicas=1,tensor_parallel_size=1,prefill_tokens=8192,
                 aggregation_wave_policy=None,aggregation_wave_tokens=None,batch_invariant=None):
        self.config=config;self.tokenizer=tokenizer;self.rows=rows;self.out=Path(out)
        self.contract=contract;self.event=event;self.update=None;self.sleeping=False
        self.batch_parity_verified=False
        runtime=contract.get('rollout_runtime',{})
        if batch_invariant is not None and type(batch_invariant) is not bool:
            raise ValueError('Rollout batch invariance must be boolean')
        requested=True if batch_invariant is None else batch_invariant
        if 'batch_invariant' in runtime and runtime['batch_invariant'] is not requested:
            raise ValueError('Actor batch invariance differs from the training runtime contract')
        if aggregation_wave_policy not in (None,'conservative','shared_prefix_estimate'):
            raise ValueError('Unknown aggregation wave policy')
        if aggregation_wave_tokens is not None and aggregation_wave_policy is None:
            raise ValueError('A wave token ceiling requires an explicit wave policy')
        self.aggregation_wave_policy=aggregation_wave_policy
        self.aggregation_wave_tokens=aggregation_wave_tokens
        self.actor=ActorGroup(python,Path(config_path).resolve(),self.out/'actor',max_seqs,memory_fraction,
            replicas=replicas,tensor_parallel_size=tensor_parallel_size,prefill_tokens=prefill_tokens,
            **({} if batch_invariant is None else dict(batch_invariant=batch_invariant)))
        self.provenance=self.actor.provenance
        if 'batch_invariant' in runtime and any(p.get('batch_invariant') is not requested
                for p in self.provenance.get('actor_replicas',[self.provenance])):
            self.actor.close()
            raise ValueError('Observed actor batch invariance differs from the training runtime contract')

    def begin(self,update,adapter):
        if self.sleeping:self.actor.wake();self.sleeping=False
        self.actor.load(adapter,update);self.update=update
        self.provenance=self.actor.provenance
        self.event(dict(event='frozen_actor_published',actor=self.actor.provenance))

    def sleep(self):
        self.actor.sleep();self.sleeping=True

    def check_next_token(self,policy=None,reference=None):
        """Compare real native and learner logits before collecting an update."""
        import torch
        messages=search_prompt(self.rows[0]['question'],'en')
        text=self.tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
        prompt=self.tokenizer(text)['input_ids']
        if reference is not None:
            if (reference['prompt_token_ids']!=prompt or reference['question_id']!=self.rows[0]['id'] or
                    reference['step']!=self.update or
                    reference['adapter_content_sha256']!=self.actor.provenance['adapter_content_sha256'] or
                    reference['learner_logprobs'].device.type!='cpu'):
                raise ValueError('Captured learner reference differs from the published frozen policy/prompt')
            probe=self.actor.probe(prompt);lp=reference['learner_logprobs'];greedy=reference['greedy']
            delta=max(abs(float(lp[int(k)])-v) for k,v in probe['logprobs'].items())
            from .numerics import compare_probability_head
            distribution=compare_probability_head(probe['logprobs'],lp.tolist())
        else:
            probe=self.actor.probe(prompt)
            ids=torch.tensor([prompt],device='cuda')
            with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
                logits=policy(input_ids=ids,use_cache=False,logits_to_keep=1).logits[0,-1].float()
                greedy=int(logits.argmax());lp=torch.log_softmax(logits,-1)
                delta=max(abs(float(lp[int(k)])-v) for k,v in probe['logprobs'].items())
                from .numerics import compare_probability_head
                distribution=compare_probability_head(probe['logprobs'],lp.cpu().tolist())
        check=dict(event='actor_learner_next_token_check',greedy_match=greedy==probe['greedy_token'],
            max_top_logprob_delta=delta,validation_input_tokens=len(prompt),validation_output_tokens=1,
            question_id=self.rows[0]['id'],probe=probe,probability_comparison=distribution,
            learner_reference_residency='captured CUDA result on CPU' if reference is not None else 'resident CUDA learner',
            diagnostic_only=True,acceptance='Actual sampled-token importance guard before backward')
        (self.out/'actor'/f'next-token-update-{self.update:06d}.json').write_text(json.dumps(check))
        self.event(check)

    def close(self):self.actor.close()

    def aggregation_waves(self,requests,identity,path):
        from .train import rollout_cache
        current=aggregation_wave_plan(requests,self.actor.provenance,self.aggregation_wave_policy,
            self.aggregation_wave_tokens,self.config.n_aggregate)
        root=path.with_suffix('.waves');cohort_hash=digest(identity)
        # Persist the partition before work. A restart may discover slightly
        # different free memory; retain its completed waves if the frozen plan
        # still fits, never silently repartition or drop completed generations.
        plan,_=rollout_cache(root/'plan.pt',dict(cohort=identity),lambda:current)
        if (len(plan['limits'])!=len(current['limits']) or
                any(old['block_size']!=new['block_size'] for old,new in zip(plan['limits'],current['limits'])) or
                any(cost['reserved_tokens']>limit['budget_tokens'] or cost['requests']>limit['max_num_seqs']
                    for wave in plan['waves'] for cost,limit in zip(wave['replicas'],current['limits']))):
            raise ValueError('Frozen aggregation wave plan no longer fits the runtime capacity')
        plan_hash=digest(plan)
        self.event(dict(event='native_aggregation_wave_plan',plan_sha256=plan_hash,plan=plan,
            current_runtime_limits=current['limits']))
        outputs=[None]*len(requests);wall=0.
        with self.actor.frozen_generation() as generate:
            if self.actor.provenance['adapter_content_sha256']!=identity['adapter']:
                raise ValueError('Frozen adapter changed before aggregation waves')
            for number,wave in enumerate(plan['waves']):
                indices=wave['indices'];selected=[requests[i] for i in indices]
                def complete():
                    result=generate(selected)
                    validate_native_outputs(result,selected)
                    return result
                result,reused=rollout_cache(root/f'wave-{number:06d}.pt',
                    dict(cohort_sha256=cohort_hash,plan_sha256=plan_hash,wave=number,indices=indices),complete)
                validate_native_outputs(result,selected)
                elapsed=result[0]['runtime']['batch_wall_seconds'];wall+=elapsed
                for index,value in zip(indices,result):
                    value['runtime']=dict(value['runtime'],aggregation_wave=number,
                        aggregation_wave_plan_sha256=plan_hash,aggregation_wave_count=len(plan['waves']))
                    outputs[index]=value
                self.event(dict(event='native_aggregation_wave_complete',wave=number,requests=len(indices),
                    reused=reused,plan_sha256=plan_hash,replicas=wave['replicas'],batch_wall_seconds=elapsed,
                    generated_tokens=sum(r['generated_tokens'] for r in result),
                    input_cached_tokens=[r.get('input_cached_tokens') for r in result],
                    num_preemptions=[r.get('request_timing',{}).get('num_preemptions') for r in result]))
        for result in outputs:result['runtime']['cohort_wall_seconds']=wall
        return outputs

    def group(self,stage,requests,attempts):
        import torch
        from .train import rollout_cache
        tokenized=[]
        for messages,cap,seed in requests:
            text=self.tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
            tokenized.append(dict(prompt_token_ids=self.tokenizer(text)['input_ids'],max_tokens=cap,seed=seed))
        identity=dict(contract_sha256=digest(self.contract),update=self.update,stage=stage,
            attempts=attempts,requests=tokenized,adapter=dict(self.actor.provenance['adapter_content_sha256']))
        path=self.out/'frozen-rollouts'/f'update-{self.update:06d}'/f'cohort-{attempts[0]:08d}-{stage}.pt'
        wave_policy=getattr(self,'aggregation_wave_policy',None) if stage=='aggregate' else None
        if wave_policy is not None:
            identity['aggregation_waves']=dict(policy=wave_policy,token_ceiling=self.aggregation_wave_tokens)
        outputs,reused=rollout_cache(path,identity,lambda:
            self.aggregation_waves(tokenized,identity,path) if wave_policy else self.actor.generate(tokenized))
        validate_native_outputs(outputs,tokenized)
        if self.actor.provenance['adapter_content_sha256']!=identity['adapter']:
            raise ValueError('Frozen adapter changed during native cohort generation')
        if not self.batch_parity_verified:
            first=outputs[0]
            reference=self.actor.generate(tokenized[:1],preferred_replica=first['runtime']['replica'])[0]
            validate_native_outputs([reference],tokenized[:1])
            if self.actor.provenance['adapter_content_sha256']!=identity['adapter']:
                raise ValueError('Frozen adapter changed during seeded replay diagnostic')
            exact_tokens=first['generated_token_ids']==reference['generated_token_ids']
            difference=(max(abs(a-b) for a,b in zip(first['sampling_log_probs'],reference['sampling_log_probs']))
                        if exact_tokens else None)
            prefix_deltas=[]
            for a,b,qa,qb in zip(first['generated_token_ids'],reference['generated_token_ids'],
                                 first['sampling_log_probs'],reference['sampling_log_probs']):
                if a!=b:break
                prefix_deltas.append(abs(qa-qb))
            runtime=self.contract.get('rollout_runtime',{})
            experimental=(runtime.get('batch_invariant') is False and
                          runtime.get('experimental_runtime')=='noninvariant_full_precision_v1')
            passed=exact_tokens and difference<=1e-6
            check=dict(event='native_single_batch_seed_check',passed=passed,diagnostic_only=experimental,
                acceptance=('Actual sampled-token learner finite/ESS guards before every optimizer step; no exact replay guarantee'
                            if experimental else 'Exact single/batch tokens and q within 1e-6'),
                exact_tokens_match=exact_tokens,same_causal_prefix_tokens=len(prefix_deltas),
                max_same_causal_prefix_logprob_difference=max(prefix_deltas) if prefix_deltas else None,
                batch_size=len(tokenized),max_logprob_difference=difference,
                validation_output_tokens=reference['generated_tokens'],
                validation_input_tokens=reference['input_tokens'],
                validation_wall_seconds=reference['runtime']['batch_wall_seconds'])
            (self.out/'actor'/f'parity-update-{self.update:06d}-{stage}.json').write_text(
                json.dumps(dict(check=check,reference=reference,request=tokenized[0])))
            self.event(check)
            if not experimental and not passed:raise ValueError('Native single/batch seeded acceptance failed')
            self.batch_parity_verified=True
        if len(outputs)!=len(requests):raise ValueError('Native actor lost a request')
        samples=[]
        for result,request,(messages,_,seed) in zip(outputs,tokenized,requests):
            tokens=result['generated_token_ids'];prompt=request['prompt_token_ids']
            prompt_hash=hashlib.sha256(json.dumps(prompt,separators=(',',':')).encode()).hexdigest()
            if (result['seed']!=seed or result['input_tokens']!=len(prompt) or
                    result['input_token_sha256']!=prompt_hash):
                raise ValueError('Native response is not aligned with the requested prompt/seed')
            samples.append(dict(ids=torch.tensor([prompt+tokens],dtype=torch.long),
                sampling_log_probs=torch.tensor([result['sampling_log_probs']],dtype=torch.float32),
                prompt_length=len(prompt),role='search' if stage=='search' else 'aggregate',
                text=self.tokenizer.decode(tokens,skip_special_tokens=True),messages=messages,
                generated_token_ids=tokens,tokens=len(tokens),finish_reason=result['finish_reason'],
                generation_seconds=result['elapsed_seconds'],seed=seed,runtime=result['runtime']))
        self.event(dict(event='native_cohort_complete',stage=stage,requests=len(samples),attempts=attempts,
            reused=reused,generated_tokens=sum(s['tokens'] for s in samples),
            input_tokens=sum(s['prompt_length'] for s in samples),
            batch_wall_seconds=outputs[0]['runtime'].get('cohort_wall_seconds',outputs[0]['runtime']['batch_wall_seconds'])))
        return samples

    def __call__(self,indices,states):
        from .train import assemble_problem
        cfg=self.config;attempts=[s['consumed'] for s in states]
        languages_=languages(cfg.condition,cfg.n_search)
        search_requests=[]
        for index,attempt in zip(indices,attempts):
            row=self.rows[index]
            if len(self.tokenizer.encode(row['question'],add_special_tokens=False))>cfg.max_question_tokens:
                raise ValueError('Question exceeds explicit limit; never silently truncate')
            for slot,language in enumerate(languages_):
                search_requests.append((search_prompt(row['question'],language),cfg.search_tokens,
                    request_seed(cfg.seed,self.update,attempt,'search',slot)))
        searches=self.group('search',search_requests,attempts)
        aggregate_requests=[];descriptors=[]
        for offset,(index,attempt) in enumerate(zip(indices,attempts)):
            traces=searches[offset*cfg.n_search:(offset+1)*cfg.n_search]
            rng=random.Random(request_seed(cfg.seed,self.update,attempt,'subsets',0))
            subsets=sample_subsets(cfg.n_search,cfg.n_subsets,cfg.subset_size,rng)
            orders=[]
            for subset_index,subset in enumerate(subsets):
                order=list(subset)
                if cfg.subset_order=='shuffle':rng.shuffle(order)
                orders.append(order)
                messages=aggregate_prompt(self.rows[index]['question'],[traces[i] for i in order])
                for slot in range(cfg.n_aggregate):
                    aggregate_requests.append((messages,cfg.aggregate_tokens,
                        request_seed(cfg.seed,self.update,attempt,'aggregate',subset_index*cfg.n_aggregate+slot)))
            descriptors.append((index,traces,subsets,orders))
        aggregates=self.group('aggregate',aggregate_requests,attempts)
        per_problem=cfg.n_subsets*cfg.n_aggregate;problems=[]
        grading_started=time.monotonic()
        for offset,(index,traces,subsets,orders) in enumerate(descriptors):
            samples=aggregates[offset*per_problem:(offset+1)*per_problem]
            groups=[samples[i:i+cfg.n_aggregate] for i in range(0,len(samples),cfg.n_aggregate)]
            problems.append(assemble_problem(self.rows[index],traces,groups,subsets,orders,cfg))
        self.event(dict(event='cohort_grading_complete',problems=len(problems),
            cpu_verification_wall_seconds=time.monotonic()-grading_started))
        return problems
