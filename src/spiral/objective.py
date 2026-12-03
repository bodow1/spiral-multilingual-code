"""Set credit from SPIRAL Algorithm 1; tokenwise IS from current Tinker docs."""
import itertools
import math


def validate_geometry(n_search, n_subsets, subset_size, n_aggregate):
    if min(n_search, n_subsets, n_aggregate) < 2 or not 1 <= subset_size < n_search:
        raise ValueError('Require N1>=2, K>=2, N2>=2, and 1<=subset size<N1')
    if n_subsets > math.comb(n_search, subset_size):
        raise ValueError('More subsets requested than distinct combinations')


def sample_subsets(n_search, n_subsets, subset_size, rng):
    return rng.sample(list(itertools.combinations(range(n_search), subset_size)), n_subsets)


def advantages(n_search, subsets, rewards):
    if n_search < 2 or len(subsets) < 2 or len(subsets) != len(rewards):
        raise ValueError('Need at least two aligned subsets')
    canonical = [tuple(sorted(s)) for s in subsets]
    if len(set(canonical)) != len(canonical):
        raise ValueError('Subsets must be distinct, including reordered duplicates')
    if len({len(s) for s in subsets}) != 1 or len({len(r) for r in rewards}) != 1:
        raise ValueError('Subsets and aggregation groups must have equal sizes')
    for subset, rs in zip(subsets, rewards):
        if not subset or len(set(subset)) != len(subset) or any(i < 0 or i >= n_search for i in subset):
            raise ValueError('Invalid subset membership')
        if len(rs) < 2 or any(not math.isfinite(float(r)) or r not in (0, 1) for r in rs):
            raise ValueError('Need at least two verified binary rewards per subset')
    values = [sum(rs) / len(rs) for rs in rewards]
    baseline = sum(values) / len(values)
    search = []
    for j in range(n_search):
        credit = [value - baseline for subset, value in zip(subsets, values) if j in subset]
        search.append(sum(credit) / len(credit) if credit else 0.0)
    aggregate = [[r - value for r in rs] for rs, value in zip(rewards, values)]
    return search, aggregate, values


def length_gate(advantage, length, target, equality):
    """Eq. 10; target and equality policy must be explicit (paper leaves both open)."""
    if target < 1 or equality not in ('retain', 'suppress') or length < 1:
        raise ValueError('Invalid explicit length policy')
    over = length > target or (length == target and equality == 'suppress')
    return 0.0 if advantage > 0 and over else advantage


def completion_log_probs(logits, input_ids, prompt_length, attention_mask=None):
    import torch
    if logits.ndim != 3 or input_ids.shape != logits.shape[:2] or not 1 <= prompt_length < input_ids.shape[1]:
        raise ValueError('Expected completion tokens after a nonempty prompt')
    pred = logits[:, prompt_length - 1:-1, :].float()
    targets = input_ids[:, prompt_length:]
    selected = torch.log_softmax(pred, dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    if attention_mask is not None:
        selected = selected * attention_mask[:, prompt_length:].to(selected.dtype)
    return selected


def tokenwise_is_loss(new_log_probs, sampling_log_probs, advantage, mask=None):
    """Unclipped token sum. Caller divides once by accepted problem count."""
    import torch
    old = sampling_log_probs.detach().to(new_log_probs.device)
    if new_log_probs.shape != old.shape:
        raise ValueError('Learner and sampling log probabilities must align')
    delta = new_log_probs - old
    if mask is not None:
        if mask.shape != delta.shape:
            raise ValueError('Mask must align with completion tokens')
        # Mask before exp so ignored padding cannot overflow.
        delta = torch.where(mask.bool(), delta, torch.zeros_like(delta))
    if not torch.isfinite(delta).all():
        raise FloatingPointError('Nonfinite importance log ratio')
    loss = -delta.exp() * float(advantage)
    if mask is not None:
        loss = loss * mask.to(loss.dtype)
    result = loss.sum()
    if not torch.isfinite(result):
        raise FloatingPointError('Nonfinite importance loss')
    return result
