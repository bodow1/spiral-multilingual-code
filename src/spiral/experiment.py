import json
import hashlib
import importlib.metadata
import random
from pathlib import Path
from .data import digest, read_jsonl
from .evaluate import judge, summarize, independent_search_metrics


from .prompts import search_prompt, aggregate_prompt, PROMPT_VERSION, prompt_hashes


def rsa_subsets(population_size, subset_size, seed):
    """N independent subsets, unique within each subset; overlap across offspring."""
    if not 1 <= subset_size <= population_size:
        raise ValueError('RSA subset size must fit the fixed population')
    rng = random.Random(seed)
    return [sorted(rng.sample(range(population_size), subset_size)) for _ in range(population_size)]


def population_metrics(traces):
    judgments = [t['judgment'] for t in traces]
    known = [j for j in judgments if j['correct'] is not None]
    correct = sum(j['correct'] is True for j in judgments)
    return dict(n=len(traces), correct=correct, judged_n=len(known),
                mean_accuracy_lower_bound=correct / len(traces),
                mean_accuracy_judged=correct / len(known) if known else None,
                empirical_any_correct=True if correct else False if len(known)==len(traces) else None,
                invalid_n=sum(j['status']=='invalid_prediction' for j in judgments),
                first_sample=judgments[0])


def languages(condition, k):
    if type(k) is not int or k < 1:
        raise ValueError('Positive integer search count required')
    if condition == 'direct':
        return ['en']
    if condition == 'english':
        return ['en'] * k
    if condition != 'mixed':
        raise ValueError('Unsupported condition')
    if k % 2:
        raise ValueError('Mixed condition requires even k')
    return ['en'] * (k // 2) + ['zh'] * (k // 2)


def run(data_path, out, backend, condition='english', k=8, search_tokens=512, aggregate_tokens=512,
        seed=230, limit=None, verifier='basic', allow_test=False, protocol=None, rsa_steps=2, subset_size=4,
        cohort_size=None, independent_samples=None):
    if min(k, search_tokens, aggregate_tokens) < 1:
        raise ValueError('k and token budgets must be positive')
    rows = read_jsonl(data_path)
    if any(r.get('split') == 'test' or r.get('source') == 'MATH500/test' or
           r.get('evaluation_role') == 'held_out_benchmark' for r in rows) and not allow_test:
        raise ValueError('Held-out test locked: select configurations on val, then explicitly pass --allow-test')
    if limit is not None:
        rows = rows[:limit]
    langs = languages(condition, k)
    independent_samples = len(langs) if independent_samples is None else independent_samples
    if type(independent_samples) is not int or independent_samples < len(langs) or independent_samples % len(langs):
        raise ValueError('Independent sample count must be a positive multiple of the population size')
    search_langs = langs * (independent_samples // len(langs))
    if cohort_size is None:cohort_size=getattr(backend,'evaluation_cohort_size',1)
    if type(cohort_size) is not int or cohort_size<1:
        raise ValueError('Positive evaluation cohort size required')
    protocol = protocol or ('direct' if condition == 'direct' else 'aggregate')
    if protocol not in ('direct', 'aggregate', 'population', 'rsa'):
        raise ValueError('Unknown evaluation protocol')
    if independent_samples != len(langs) and protocol not in ('population', 'rsa'):
        raise ValueError('Extra independent samples require population or RSA evaluation')
    if (protocol == 'direct') != (condition == 'direct'):
        raise ValueError('Direct evaluation requires the shared English direct condition')
    if protocol == 'rsa' and (type(rsa_steps) is not int or rsa_steps < 2 or not 1 <= subset_size <= len(langs)):
        raise ValueError('RSA requires at least two steps and a subset fitting the population')
    config = {'condition': condition, 'k': len(langs), 'search_tokens': search_tokens, 'aggregate_tokens': aggregate_tokens,
              'seed': seed, 'verifier': verifier, 'data_hash': digest(rows), 'backend': backend.provenance, 'prompt_version': PROMPT_VERSION,
              'protocol': protocol, 'rsa_steps': rsa_steps if protocol == 'rsa' else None,
              'subset_size': subset_size if protocol == 'rsa' else None,
              'rsa_subset_order': 'index' if protocol == 'rsa' else None,
              'evaluation_cohort_size':cohort_size, 'independent_samples':independent_samples,
              'prompt_sha256':prompt_hashes(),
              'evaluation_source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    config['grader_versions']=({p:importlib.metadata.version(p) for p in ('math-verify','sympy')}
                               if verifier=='math_verify' else {'verifier':'basic'})
    config_id = digest(config)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    mp = out / 'config.json'
    if mp.exists() and json.loads(mp.read_text()) != config:
        raise ValueError('Existing output uses a different config/data/model. Choose a new output directory.')
    mp.write_text(json.dumps(config, indent=2))
    cache_dir = out / 'cache'
    cache_dir.mkdir(exist_ok=True)

    def generate_group(requests):
        paths=[cache_dir/(digest([config_id,*request])+'.json') for request in requests]
        results=[json.loads(p.read_text()) if p.exists() else None for p in paths]
        missing=[i for i,r in enumerate(results) if r is None]

        def save(i,result):
            result=dict(result,messages=requests[i][0]);path=paths[i]
            temp=path.with_suffix('.tmp');temp.write_text(json.dumps(result,ensure_ascii=False));temp.replace(path)
            results[i]=result

        if missing:
            if hasattr(backend,'generate_many'):
                generated=backend.generate_many([requests[i] for i in missing])
                if len(generated)!=len(missing):raise ValueError('Backend group lost a generation')
                for i,result in zip(missing,generated):save(i,result)
            else:
                for i in missing:save(i,backend.generate(*requests[i]))
        return results

    output_path = out / 'results.jsonl'
    prior = read_jsonl(output_path) if output_path.exists() else []
    done = {r['id'] for r in prior if 'error' not in r}
    results = {r['id']: r for r in prior}
    def question(row):
        """Yield request groups; the coordinator batches independent questions."""
        traces = []
        result = {'id': row['id'], 'question': row['question'], 'config_id': config_id, 'mock': backend.mock}
        try:
            example_seed = (seed + int(digest(row['id'])[:8], 16)) % (2**31)
            generations=yield [(search_prompt(row['question'],lang),search_tokens,example_seed+i)
                                for i,lang in enumerate(search_langs)]
            for generation,lang in zip(generations,search_langs):
                traces.append(dict(generation, language=lang,
                    judgment=judge(generation['text'],row.get('answer'),row.get('solution',''),verifier)))
            result['trajectories'] = traces
            result['search_generated_tokens'] = sum(t['generated_tokens'] for t in traces)
            if protocol in ('population', 'rsa'):
                result['independent_search'] = independent_search_metrics(traces)
                result['rsa_initial_search_generated_tokens'] = sum(t['generated_tokens'] for t in traces[:len(langs)])
                result['independent_extra_search_generated_tokens'] = sum(t['generated_tokens'] for t in traces[len(langs):])
                traces = traces[:len(langs)]  # Fixed prefix, never chosen using grades.
                populations = [dict(step=1, traces=traces, metrics=population_metrics(traces))]
                result['populations'] = populations
                result['aggregation_generated_tokens'] = 0
                for step in range(2, (rsa_steps if protocol == 'rsa' else 1) + 1):
                    subsets = rsa_subsets(len(langs), subset_size, example_seed + 9999 + step - 2)
                    current = []
                    population = dict(step=step,subsets=subsets,traces=current)
                    populations.append(population)
                    generations=yield [(aggregate_prompt(row['question'],[traces[j] for j in subset]),
                                        aggregate_tokens,example_seed+10000*(step-1)+i)
                                       for i,subset in enumerate(subsets)]
                    for generation in generations:
                        current.append(dict(generation, language='en',
                            judgment=judge(generation['text'],row.get('answer'),row.get('solution',''),verifier)))
                        result['aggregation_generated_tokens'] += generation['generated_tokens']
                    population['metrics'] = population_metrics(current)
                    traces = current  # Replace all N members; never partition/shrink the population.
                result['judgment'] = traces[0]['judgment']
                result['single_answer_policy'] = 'fixed_first_member_of_final_population; no oracle selection'
            elif condition == 'direct':
                final = traces[0]['text']
                result['aggregation_generated_tokens'] = 0
            else:
                agg = (yield [(aggregate_prompt(row['question'],traces),aggregate_tokens,example_seed+10000)])[0]
                result['aggregation'] = agg
                result['aggregation_generated_tokens'] = agg['generated_tokens']
                final = agg['text']
            if protocol not in ('population', 'rsa'):
                result['judgment'] = judge(final, row.get('answer'), row.get('solution', ''), verifier)
        except Exception as e:
            result.update(error=repr(e))
            result.setdefault('trajectories',traces)
            result.setdefault('search_generated_tokens',sum(t['generated_tokens'] for t in result['trajectories']))
        return result

    def commit(result):
        results[result['id']]=result
        temp = output_path.with_suffix('.tmp')
        temp.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in results.values()))
        temp.replace(output_path)

    pending=[row for row in rows if row['id'] not in done]
    for start in range(0,len(pending),cohort_size):
        active=[]
        for row in pending[start:start+cohort_size]:
            generator=question(row)
            active.append((generator,next(generator)))
        while active:
            requests=[request for _,group in active for request in group]
            try:
                generated=generate_group(requests)
            except Exception as error:
                for generator,_ in active:
                    try:generator.throw(error)
                    except StopIteration as finished:commit(finished.value)
                break
            offset=0;following=[]
            for generator,group in active:
                values=generated[offset:offset+len(group)];offset+=len(group)
                try:following.append((generator,generator.send(values)))
                except StopIteration as finished:commit(finished.value)
            active=following
    summary = summarize(list(results.values()))
    calls=[json.loads(p.read_text()) for p in cache_dir.glob('*.json')]
    summary['completed_call_cache']=dict(n=len(calls),
        output_tokens=sum(c['generated_tokens'] for c in calls),
        input_tokens=sum(c.get('input_tokens',0) for c in calls),
        generation_seconds=sum(c.get('elapsed_seconds',0) for c in calls),
        scope='Includes successful cached calls from unfinished/error rows; excludes uncaptured partial generation work')
    (out / 'summary.json').write_text(json.dumps(summary, indent=2))
    return summary
