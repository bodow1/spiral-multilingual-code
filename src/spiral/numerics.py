"""Probability-mass diagnostics for cross-runtime likelihood comparisons."""
import math


IMPORTANCE_GUARD=dict(min_normalized_token_ess=.98)
IMPORTANCE_EXTREMA_WARNING=dict(min_ratio=.5,max_ratio=2.)


def _audit_statistics(result):
    result['guard']=IMPORTANCE_GUARD.copy()
    result['passed']=result['normalized_token_ess']>=IMPORTANCE_GUARD['min_normalized_token_ess']
    result['extrema_warning_limits']=IMPORTANCE_EXTREMA_WARNING.copy()
    result['extrema_warning']=(result['ratio_min']<IMPORTANCE_EXTREMA_WARNING['min_ratio'] or
                              result['ratio_max']>IMPORTANCE_EXTREMA_WARNING['max_ratio'])
    return result


def audit_importance(learner_logprobs,sampling_logprobs):
    result=importance_statistics(learner_logprobs,sampling_logprobs)
    return _audit_statistics(result)


def audit_pooled_importance(audits):
    """Pool actual active-token moments, never average per-completion ESS."""
    if not audits:raise ValueError('Nonempty active importance audits required')
    n=sum(a['tokens'] for a in audits)
    total=math.fsum(a['ratio_sum'] for a in audits)
    squares=math.fsum(a['ratio_square_sum'] for a in audits)
    if n<=0 or not math.isfinite(total+squares) or total<=0 or squares<=0:
        raise FloatingPointError('Invalid pooled importance moments')
    ess=total*total/squares
    return _audit_statistics(dict(tokens=n,ratio_sum=total,ratio_square_sum=squares,
        ratio_mean=total/n,ratio_min=min(a['ratio_min'] for a in audits),
        ratio_max=max(a['ratio_max'] for a in audits),weight_second_moment=squares/n,
        normalized_token_ess=ess/n,effective_token_n=ess,
        largest_normalized_weight=max(a['ratio_max'] for a in audits)/total,clipped=False))


def importance_statistics(learner_logprobs,sampling_logprobs):
    """Actual, unclipped p/q weights; ESS measures weight concentration only."""
    import torch
    new=torch.as_tensor(learner_logprobs,dtype=torch.float64).detach().cpu().flatten()
    old=torch.as_tensor(sampling_logprobs,dtype=torch.float64).detach().cpu().flatten()
    if not new.numel() or new.shape!=old.shape or not torch.isfinite(new-old).all():
        raise ValueError('Aligned finite token log probabilities required')
    delta=new-old;weights=delta.exp()
    if not torch.isfinite(weights).all():raise FloatingPointError('Nonfinite importance weights')
    ess=float(weights.sum().square()/weights.square().sum())
    absolute=delta.abs()
    return dict(tokens=new.numel(),ratio_min=float(weights.min()),ratio_max=float(weights.max()),
        ratio_mean=float(weights.mean()),ratio_p05=float(torch.quantile(weights,.05)),
        ratio_p50=float(torch.quantile(weights,.5)),ratio_p95=float(torch.quantile(weights,.95)),
        normalized_token_ess=ess/new.numel(),effective_token_n=ess,
        median_abs_logprob_delta=float(torch.quantile(absolute,.5)),
        p95_abs_logprob_delta=float(torch.quantile(absolute,.95)),
        p99_abs_logprob_delta=float(torch.quantile(absolute,.99)),
        max_abs_logprob_delta=float(absolute.max()),
        mean_actor_minus_learner_logprob=float(-delta.mean()),
        sequence_log_ratio_sum=float(delta.sum()),
        sequence_ratio=float(delta.sum().exp()),
        ratio_sum=float(weights.sum()),ratio_square_sum=float(weights.square().sum()),
        clipped=False)


def compare_probability_head(native_logprobs,learner_logprobs):
    """Bound total variation without pretending a top-k head is the full support."""
    rows=[]
    for token,value in native_logprobs.items():
        token=int(token);other=float(learner_logprobs[token]);value=float(value)
        if not math.isfinite(value+other):raise ValueError('Nonfinite numeric probe')
        rows.append(dict(token=token,native_logprob=value,learner_logprob=other,
                         native_probability=math.exp(value),learner_probability=math.exp(other),
                         absolute_logprob_delta=abs(value-other)))
    p=sum(r['native_probability'] for r in rows);q=sum(r['learner_probability'] for r in rows)
    l1=sum(abs(r['native_probability']-r['learner_probability']) for r in rows)
    p_tail=max(0.,1-p);q_tail=max(0.,1-q)
    return dict(compared_tokens=len(rows),native_head_mass=p,learner_head_mass=q,
        total_variation_lower_bound=(l1+abs(p_tail-q_tail))/2,
        total_variation_upper_bound=min(1.,(l1+p_tail+q_tail)/2),
        max_absolute_logprob_delta=max(r['absolute_logprob_delta'] for r in rows),
        largest_logprob_differences=sorted(rows,key=lambda r:r['absolute_logprob_delta'],reverse=True)[:10])
