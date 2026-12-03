import hashlib
import json
import random
import re
import unicodedata
from pathlib import Path


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def normalized_prompt(s):
    return re.sub(r'\s+', '', unicodedata.normalize('NFKC', s)).casefold()


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    with open(path, 'w') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')


def prepared_split(config, path, allowed_splits):
    """Verify the pinned manifest and exact split before loading any model."""
    path = Path(path)
    manifest = path.parent / 'manifest.json'
    if not manifest.is_file() or hashlib.sha256(manifest.read_bytes()).hexdigest() != config.data_manifest_sha256:
        raise ValueError('Prepared dataset manifest missing or differs from pinned SHA-256')
    metadata = json.loads(manifest.read_text())
    rows = read_jsonl(path)
    splits = {r.get('split') for r in rows}
    if not rows or len(splits) != 1 or not splits.issubset(allowed_splits):
        raise ValueError('Dataset split is empty, mixed, or not allowed for this command')
    split = next(iter(splits))
    if split != 'test' and any(str(r.get('source', '')).endswith('/test') or
                              r.get('evaluation_role') == 'held_out_benchmark' for r in rows):
        raise ValueError('Held-out test rows cannot enter training/validation')
    if digest(rows) != metadata.get('split_hashes', {}).get(split):
        raise ValueError('Rows differ from the pinned prepared split')
    return rows


def record(row, source, index):
    question = row.get('problem', row.get('question'))
    if not isinstance(question, str) or not question.strip():
        raise ValueError(f'Missing question at {source}:{index}')
    return {'id': digest([source, index, question])[:24], 'question': question,
            'solution': row.get('solution', ''), 'answer': row.get('answer'),
            'subject': row.get('subject', row.get('type')), 'level': row.get('level'),
            'source': source, 'source_index': index, 'prompt_hash': digest(normalized_prompt(question))}


def prepare(train_rows, test_rows, out, train_n=2000, val_n=200, seed=230, provenance=None):
    out = Path(out)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError('Output directory is not empty; use a new directory to preserve manifests')
    if train_n < 0 or val_n < 0:
        raise ValueError('Split sizes must not be negative')
    from itertools import chain
    for row in chain(train_rows, test_rows):
        answer = row.get('answer')
        if type(answer) not in (str, int) or not str(answer).strip():
            raise ValueError('Every row needs a nonempty string or integer answer')
    tests = [record({'question': r.get('problem', r.get('question')), 'answer': str(r['answer'])},
                    'local/test', i) for i, r in enumerate(test_rows)]
    test_hashes = {r['prompt_hash'] for r in tests}
    if len(test_hashes) != len(tests):
        raise ValueError('Duplicate normalized questions in test data')
    unique, removed_test, removed_dup = {}, 0, 0
    for i, r in enumerate(train_rows):
        if (r.get('split') == 'test' or r.get('evaluation_role') == 'held_out_benchmark'
                or str(r.get('source', '')).endswith('/test')):
            raise ValueError('Held-out rows cannot be used as training input')
        r = record({'question': r.get('problem', r.get('question')), 'answer': str(r['answer'])},
                   'local/train', i)
        h = r['prompt_hash']
        if h in test_hashes:
            removed_test += 1
        elif h in unique:
            removed_dup += 1
        else:
            unique[h] = r
    rows = sorted(unique.values(), key=lambda r: r['prompt_hash'])
    random.Random(seed).shuffle(rows)
    if len(rows) < train_n + val_n:
        raise ValueError(f'Only {len(rows)} unique non-test rows, need {train_n + val_n}')
    splits = {'train': rows[:train_n], 'val': rows[train_n:train_n + val_n], 'test': tests}
    for split, records in splits.items():
        for row in records:
            row['split'] = split
    manifest = {'seed': seed, 'provenance': provenance or {}, 'overlap_policy': 'NFKC + casefold + whitespace removal; exclude train/test overlap before split',
                'removed_train_test_overlap': removed_test, 'removed_train_duplicates': removed_dup,
                'split_hashes': {k: digest(v) for k, v in splits.items()},
                'split_ids': {k: [r['id'] for r in v] for k, v in splits.items()}}
    out.mkdir(parents=True, exist_ok=True)
    for k, v in splits.items():
        write_jsonl(out / (k + '.jsonl'), v)
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    return manifest
