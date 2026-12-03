import re
from fractions import Fraction
from collections import Counter
import math


def independent_search_metrics(traces, ks=(1, 2, 4, 8, 16, 32, 64, 128)):
    """Estimate coverage from independent samples, never from RSA offspring.

    English draws use the standard without-replacement pass@k estimator.
    Mixed draws use equal quotas from each language; k=1 reports the English
    single-sample mean. Unknown grades yield bounds rather than false rewards.
    """
    groups = {}
    for trace in traces:
        groups.setdefault(trace['language'], []).append(trace['judgment']['correct'])
    if set(groups) not in ({'en'}, {'en', 'zh'}):
        raise ValueError('Independent search requires English or English/Chinese samples')
    if 'zh' in groups and len(groups['en']) != len(groups['zh']):
        raise ValueError('Mixed independent search must have equal language quotas')

    def failure(values, count, unknown_correct):
        n = len(values)
        correct = sum(v is True or (v is None and unknown_correct) for v in values)
        return math.comb(n-correct, count) / math.comb(n, count) if n-correct >= count else 0.0

    curve = {}
    for k in ks:
        if type(k) is not int or k < 1:
            raise ValueError('pass@k counts must be positive integers')
        allocation = {'en': k} if 'zh' not in groups or k == 1 else {'en': k//2, 'zh': k//2}
        if 'zh' in allocation and k % 2:
            raise ValueError('Mixed pass@k requires an even quota, except the English k=1 control')
        if any(count > len(groups[lang]) for lang, count in allocation.items()):
            continue
        curve[str(k)] = {
            'lower_bound': 1-math.prod(failure(groups[lang], count, False) for lang, count in allocation.items()),
            'upper_bound': 1-math.prod(failure(groups[lang], count, True) for lang, count in allocation.items()),
            'language_quota': allocation,
        }
    return dict(n=len(traces), by_language={lang: dict(n=len(values),
                correct=sum(v is True for v in values), unknown=sum(v is None for v in values))
                for lang, values in groups.items()}, pass_at_k=curve,
                estimator='without_replacement; balanced_language_strata_for_mixed_k_ge_2',
                first_english=next(t['judgment'] for t in traces if t['language']=='en'))


def boxed(text):
    """Last balanced box, or a single unbraced digit followed by a delimiter.

    The latter handles valid TeX in two source MATH solutions. Ambiguous
    unbraced multi-digit/decimal expressions remain unsupported.
    """
    matches = list(re.finditer(r'\\(?:boxed|fbox)(?:\s*\{|\s+([0-9])(?=$|[\s$,;:!?]|\.(?!\d)))', text))
    for m in reversed(matches):
        if m.group(1) is not None:
            return m.group(1)
        depth, start = 1, m.end()
        for i in range(start, len(text)):
            depth += (text[i] == '{') - (text[i] == '}')
            if depth == 0:
                return text[start:i].strip()
    return None


def numeric(s):
    s = s.strip().replace(' ', '')
    if ',' in s:
        if not re.fullmatch(r'-?\d{1,3}(?:,\d{3})+(?:\.\d+)?', s):
            raise ValueError('ambiguous comma expression')
        s = s.replace(',', '')
    m = re.fullmatch(r'\\(?:d?frac)\{(-?\d+)\}\{(-?\d+)\}', s)
    if m:
        return Fraction(int(m[1]), int(m[2]))
    if re.fullmatch(r'-?\d+(?:\.\d+)?(?:/-?\d+)?', s):
        return Fraction(s)
    raise ValueError('not a supported scalar')


def judge(prediction, answer=None, solution='', verifier='basic'):
    pred = boxed(prediction)
    gold = str(answer) if answer is not None else boxed(solution)
    if pred is None:
        return {'status': 'invalid_prediction', 'correct': False, 'prediction': None, 'gold': gold}
    if gold is None:
        return {'status': 'invalid_gold', 'correct': None, 'prediction': pred, 'gold': None}
    if verifier == 'math_verify':
        from math_verify import parse, verify
        try:
            p, g = parse('$\\boxed{' + pred + '}$'), parse('$\\boxed{' + gold + '}$')
            if not p or not g:
                status, correct = 'unsupported', None
            else:
                status, correct = 'verified', bool(verify(g, p))
        except Exception as e:
            return {'status': 'verifier_error', 'correct': None, 'error': repr(e), 'prediction': pred, 'gold': gold}
    else:
        try:
            correct, status = numeric(pred) == numeric(gold), 'numeric_verified'
        except (ValueError, ZeroDivisionError):
            if re.sub(r'\s+', '', pred) == re.sub(r'\s+', '', gold):
                correct, status = True, 'exact_match'
            else:
                correct, status = None, 'unsupported'
    return {'status': status, 'correct': correct, 'prediction': pred, 'gold': gold}


def summarize(rows):
    counts = Counter(r.get('judgment', {}).get('status', 'run_error') for r in rows)
    valid = [r for r in rows if r.get('judgment', {}).get('correct') is not None]
    correct = sum(r.get('judgment', {}).get('correct') is True for r in rows)
    search = [t for r in rows for t in r.get('trajectories', [])]
    aggregates = [r['aggregation'] for r in rows if 'aggregation' in r]
    aggregates += [t for r in rows for p in r.get('populations',[])[1:] for t in p['traces']]
    generations = search + aggregates
    result = {'generation_elapsed_seconds': sum(g.get('elapsed_seconds', 0) for g in generations),
            'search_length_capped_n': sum(g.get('finish_reason') == 'length' for g in search),
            'aggregation_length_capped_n': sum(g.get('finish_reason') == 'length' for g in aggregates),
            'generation_n': len(generations), 'n': len(rows), 'correct': correct, 'accuracy_lower_bound_all_rows': correct / len(rows) if rows else None,
            'accuracy_on_judged_rows': correct / len(valid) if valid else None, 'judged_n': len(valid), 'statuses': dict(counts),
            'search_generated_tokens': sum(r.get('search_generated_tokens', 0) for r in rows),
            'aggregation_generated_tokens': sum(r.get('aggregation_generated_tokens', 0) for r in rows),
            'input_tokens': sum(g.get('input_tokens',0) for g in generations),
            'mock': any(r.get('mock', False) for r in rows)}
    steps = sorted({p['step'] for r in rows for p in r.get('populations',[]) if 'metrics' in p})
    if steps:
        result['single_answer_policy'] = 'fixed_first_member; population mean reported separately'
        result['population_steps'] = {}
        for step in steps:
            metrics = [p['metrics'] for r in rows for p in r.get('populations',[]) if p['step']==step and 'metrics' in p]
            result['population_steps'][str(step)] = dict(
                questions_n=len(metrics), samples_n=sum(m['n'] for m in metrics),
                judged_samples_n=sum(m['judged_n'] for m in metrics), invalid_samples_n=sum(m['invalid_n'] for m in metrics),
                mean_accuracy_lower_bound=sum(m['mean_accuracy_lower_bound'] for m in metrics)/len(metrics),
                empirical_any_correct_questions=sum(m['empirical_any_correct'] is True for m in metrics),
                empirical_any_correct_unknown_questions=sum(m['empirical_any_correct'] is None for m in metrics),
                empirical_any_correct_lower_bound=sum(m['empirical_any_correct'] is True for m in metrics)/len(metrics),
                first_sample_correct=sum(m['first_sample']['correct'] is True for m in metrics))
    independent = [r['independent_search'] for r in rows if 'independent_search' in r]
    if independent:
        ks = sorted({k for m in independent for k in m['pass_at_k']}, key=int)
        result['independent_search'] = dict(questions_n=len(independent),
            samples_n=sum(m['n'] for m in independent),
            first_english_correct=sum(m['first_english']['correct'] is True for m in independent),
            pass_at_k={k: dict(
                lower_bound=sum(m['pass_at_k'][k]['lower_bound'] for m in independent)/len(independent),
                upper_bound=sum(m['pass_at_k'][k]['upper_bound'] for m in independent)/len(independent))
                for k in ks if all(k in m['pass_at_k'] for m in independent)},
            estimator=independent[0]['estimator'])
        result['rsa_initial_search_generated_tokens'] = sum(r.get('rsa_initial_search_generated_tokens', 0) for r in rows)
        result['independent_extra_search_generated_tokens'] = sum(r.get('independent_extra_search_generated_tokens', 0) for r in rows)
    return result
