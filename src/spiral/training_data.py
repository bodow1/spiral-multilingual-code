"""Reconstruct SPIRAL's named data sources without claiming its unpublished filter.

No repository code, model weights, generation, or credentials are used. The pure
``prepare_records`` function accepts a tokenizer length callback and gold checker;
network access and immutable artifact writing are separate explicit operations.
"""
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from difflib import SequenceMatcher
from functools import lru_cache
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import unicodedata

from .data import digest, normalized_prompt, read_jsonl, write_jsonl


@dataclass(frozen=True)
class TrainingSource:
    name: str
    dataset_id: str
    revision: str
    filename: str
    file_sha256: str
    upstream_split: str
    expected_rows: int
    license: str
    project_role: str = 'training_candidate'

    def validate(self):
        if not re.fullmatch(r'[a-z][a-z0-9_-]*', self.name):
            raise ValueError('Invalid training source name')
        if not re.fullmatch(r'[\w.-]+/[\w.-]+', self.dataset_id):
            raise ValueError('Expected public dataset ID')
        if not re.fullmatch(r'[0-9a-f]{40}', self.revision) or not re.fullmatch(r'[0-9a-f]{64}', self.file_sha256):
            raise ValueError('Source revision and SHA-256 must be pinned')
        path = PurePosixPath(self.filename)
        if path.is_absolute() or '..' in path.parts or path.suffix != '.jsonl':
            raise ValueError('Expected safe relative JSONL filename')
        if type(self.expected_rows) is not int or self.expected_rows < 1 or not self.license:
            raise ValueError('Missing source count/license')
        if self.upstream_split not in ('train', 'test') or self.project_role != 'training_candidate':
            raise ValueError('Explicit upstream split and project training role required')


def load_catalog(path):
    payload = json.loads(Path(path).read_text())
    if payload.get('schema') != 'spiral-training-sources-v1':
        raise ValueError('Unknown training catalog')
    sources = [TrainingSource(**s) for s in payload['sources']]
    for source in sources:
        source.validate()
    if not sources or len({s.name for s in sources}) != len(sources):
        raise ValueError('Duplicate/empty sources')
    return sources


def download_source(source, cache_dir, offline=False):
    """Fetch only a pinned JSONL through a public, credential-free HTTP session."""
    source.validate()
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / f'{source.name}-{source.revision}.jsonl'
    if not path.exists():
        if offline:
            raise FileNotFoundError(path)
        import requests
        url = f'https://huggingface.co/datasets/{source.dataset_id}/resolve/{source.revision}/{source.filename}'
        temporary = path.with_suffix('.partial')
        try:
            # A no-op auth handler prevents .netrc without sending credentials.
            with requests.get(url, auth=lambda request: request, stream=True, timeout=60) as response:
                response.raise_for_status()
                with temporary.open('wb') as handle:
                    for chunk in response.iter_content(1024 * 1024):
                        handle.write(chunk)
            if hashlib.sha256(temporary.read_bytes()).hexdigest() != source.file_sha256:
                raise ValueError(f'{source.name}: downloaded source SHA-256 mismatch')
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    if hashlib.sha256(path.read_bytes()).hexdigest() != source.file_sha256:
        raise ValueError(f'{source.name}: cached source SHA-256 mismatch')
    rows = read_jsonl(path)
    if len(rows) != source.expected_rows:
        raise ValueError(f'{source.name}: source row count mismatch')
    return rows


def pinned_token_length(tokenizer_path, expected_sha256):
    """Load the data-only tokenizer JSON, never AutoModel or remote Python."""
    from tokenizers import Tokenizer
    path = Path(tokenizer_path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected_sha256:
        raise ValueError('Tokenizer SHA-256 mismatch')
    tokenizer = Tokenizer.from_file(str(path))
    return lambda text: len(tokenizer.encode(text, add_special_tokens=False).ids)


@lru_cache(maxsize=100000)
def _parsed_gold(answer):
    from math_verify import parse
    # LaTeX parsers can turn arbitrary English prose into products of letters.
    if (re.fullmatch(r'[A-Za-z\s.,!?]+', answer) and len(answer.strip()) > 1
            and answer.strip().lower() not in ('yes', 'no', 'none')):
        return []
    try:
        parsed = parse('$\\boxed{' + answer + '}$', fallback_mode='no_fallback', parsing_timeout=2)
        return parsed if parsed and all(not isinstance(value, str) for value in parsed) else []
    except Exception:
        return []


def gold_parseable(answer):
    """Require a real symbolic parse, not math_verify's default string fallback."""
    return bool(_parsed_gold(answer))


def gold_equivalent(left, right):
    """True/False for parsed targets; None when equivalence cannot be checked."""
    from math_verify import verify
    a, b = _parsed_gold(left), _parsed_gold(right)
    if not a or not b:
        return None
    try:
        return bool(verify(a, b) and verify(b, a))
    except Exception:
        return None


def content_reasons(question):
    """Conservative textual flags; ordinary geometric figures are not excluded."""
    reasons = []
    # Project English-input quality assumption, not a disclosed SPIRAL filter.
    cjk_count = len(re.findall(r'[\u3400-\u9fff]', question))
    non_whitespace_count = len(re.sub(r'\s', '', question))
    if cjk_count >= 50 and cjk_count > .1 * non_whitespace_count:
        reasons.append('substantial_cjk_prose')
    if (re.search(r'\b(?:prove|show)\s+that\b|\bgive\s+a\s+proof\b|\bprove\s+(?:the|this)\s+', question, re.I)
            and not re.search(r'\b(?:find|compute|calculate|determine|what|how\s+many)\b', question, re.I)):
        reasons.append('proof_request')
    if re.search(r'!\[[^\]]*\]\(|<img\b|\[asy\]|\\includegraphics|'
                 r'\b(?:the|this|following|given|accompanying)\s+image\s+(?:shows|depicts|illustrates)\b|'
                 r'\b(?:shown|depicted|pictured)\s+(?:below|above|in\s+(?:the\s+)?(?:figure|diagram|picture))\b|'
                 r'\b(?:following|accompanying|attached)\s+(?:figure|diagram|picture)\b|'
                 r'\b(?:figure|diagram|picture)\s+(?:below|above)\b', question, re.I):
        reasons.append('figure_dependency')
    return reasons


def lexical_tokens(text):
    # Unlike exact normalization, preserve token boundaries and math punctuation.
    text = unicodedata.normalize('NFKC', text).casefold()
    return re.findall(r'\\[a-z]+|[a-z]+|\d+(?:\.\d+)?|[^\s]', text)


def _shingles(tokens):
    return {tuple(tokens[i:i + 5]) for i in range(max(0, len(tokens) - 4))}


def _sketch(tokens):
    shingles = _shingles(tokens)
    return sorted({hashlib.blake2b('\x1f'.join(s).encode(), digest_size=8).digest()
                   for s in shingles})[:24]


def near_pairs(questions, heldout_count=0):
    """Deterministic lexical screen, not a claim of exhaustive semantic dedup.

    Bottom-24 5-token shingles retrieve candidates with >=3 shared anchors.
    Common anchors (>200 documents) cannot generate training/training candidates.
    Heldout anchors are always retained. Full Jaccard and sequence similarity
    must pass; a shared boilerplate fragment alone cannot quarantine anything.
    """
    tokens = [lexical_tokens(q) for q in questions]
    sketches = [_sketch(t) if len(t) >= 20 else [] for t in tokens]
    frequencies = Counter(s for sketch in sketches for s in sketch)
    index = defaultdict(list)
    for i, sketch in enumerate(sketches):
        candidates = Counter()
        for anchor in sketch:
            candidates.update(index[anchor])
        for j, shared in sorted(candidates.items()):
            if shared < 3 or min(len(tokens[i]), len(tokens[j])) / max(len(tokens[i]), len(tokens[j])) < .8:
                continue
            a, b = _shingles(tokens[i]), _shingles(tokens[j])
            jaccard = len(a & b) / len(a | b)
            if jaccard < .8:
                continue
            sequence = SequenceMatcher(None, tokens[i], tokens[j], autojunk=False).ratio()
            if sequence < .9:
                continue
            yield {'left': j, 'right': i, 'shingle_jaccard': round(jaccard, 8),
                   'token_sequence_ratio': round(sequence, 8),
                   'confirmed': jaccard >= .8 and sequence >= .95}
        for anchor in sketch:
            if i < heldout_count or frequencies[anchor] <= 200:
                index[anchor].append(i)


class _Clusters:
    def __init__(self, n):
        self.parents = list(range(n))

    def find(self, i):
        while self.parents[i] != i:
            self.parents[i] = self.parents[self.parents[i]]
            i = self.parents[i]
        return i

    def join(self, i, j):
        a, b = self.find(i), self.find(j)
        self.parents[max(a, b)] = min(a, b)


def proportional_validation(clusters, count, seed):
    """Select whole clusters with Hamilton quotas by source-membership stratum."""
    strata = defaultdict(list)
    for cluster in clusters:
        names = tuple(sorted({a['name'] for row in cluster for a in row['source_aliases']}))
        strata[names].append(cluster)
    sizes = {key: sum(map(len, groups)) for key, groups in strata.items()}
    total = sum(sizes.values())
    if type(count) is not int or count < 1 or total <= count:
        raise ValueError('Insufficient eligible rows for requested validation and training')
    quotas = {key: count * size // total for key, size in sizes.items()}
    remainders = sorted(sizes, key=lambda key: (-(count * sizes[key] % total), key))
    for key in remainders[:count - sum(quotas.values())]:
        quotas[key] += 1
    selected = set()
    for key, groups in sorted(strata.items()):
        # A bounded subset-sum proves an exact quota without splitting a cluster.
        # Stop as soon as reachable; hashed ordering gives deterministic selection.
        groups = sorted(groups, key=lambda group: digest([seed, group[0]['cluster_id']]))
        target = quotas[key]
        reachable = {0: ()}
        for group in groups:
            size = len(group)
            for previous in sorted(list(reachable), reverse=True):
                new = previous + size
                if new <= target and new not in reachable:
                    reachable[new] = reachable[previous] + (group[0]['cluster_id'],)
            if target in reachable:
                break
        if target not in reachable:
            raise ValueError(f'Cannot fill exact validation quota without splitting clusters: {key}')
        selected.update(reachable[target])
    return selected, {'|'.join(key): {'eligible_rows': sizes[key], 'validation_rows': quotas[key]}
                      for key in sorted(strata)}


def prepare_records(sources, datasets, heldout, token_length, gold_check=gold_parseable,
                    validation_n=1024, seed=230, max_question_tokens=1024, progress=None,
                    answer_equivalence=gold_equivalent):
    """Pure preparation: return splits, audit, quarantine and near-candidate records.

    ``heldout`` maps suite names to already prepared rows. Every alias is audited;
    near variants remain distinct problems but cannot cross train/validation.
    """
    names = [s.name for s in sources]
    if len(set(names)) != len(names) or set(names) != set(datasets) or not sources:
        raise ValueError('Sources and datasets must match uniquely')
    if not heldout or any(not rows for rows in heldout.values()):
        raise ValueError('Nonempty heldout references required')
    protected = []
    for suite, rows in sorted(heldout.items()):
        for i, row in enumerate(rows):
            question = row.get('question', row.get('problem'))
            if not isinstance(question, str) or not question.strip() or row.get('split') != 'test':
                raise ValueError('Heldout references must be valid test questions')
            protected.append({'question': question, 'suite': suite, 'id': f'heldout:{suite}:{row.get("id", i)}'})
    groups = defaultdict(list)
    quarantine = []
    raw_counts = {}
    cjk_counts = {}
    for source in sorted(sources, key=lambda s: s.name):
        source.validate()
        if len(datasets[source.name]) != source.expected_rows:
            raise ValueError(f'{source.name}: source row count mismatch')
        raw_counts[source.name] = len(datasets[source.name])
        cjk_counts[source.name] = 0
        for i, item in enumerate(datasets[source.name]):
            alias = {'name': source.name, 'dataset_id': source.dataset_id, 'revision': source.revision,
                     'upstream_split': source.upstream_split, 'row_index': i, 'license': source.license}
            question, answer = item.get('problem'), item.get('answer')
            alias['answer'] = answer
            if not isinstance(question, str) or not question.strip():
                quarantine.append({'source_aliases': [alias], 'reasons': ['missing_problem']})
                continue
            cjk_counts[source.name] += bool(re.search(r'[\u3400-\u9fff]', question))
            key = digest(normalized_prompt(question))
            groups[key].append((question, answer, alias, item))
    rows = []
    duplicates = 0
    equivalent_duplicate_groups = 0
    for key, entries in sorted(groups.items()):
        aliases = [entry[2] for entry in entries]
        question, answer, _, original = entries[0]
        duplicates += len(entries) - 1
        reasons = []
        answers = sorted({a.strip() for _, a, _, _ in entries if isinstance(a, str) and a.strip()})
        if len(answers) > 1:
            comparisons = [answer_equivalence(answers[0], other) for other in answers[1:]]
            if all(value is True for value in comparisons):
                equivalent_duplicate_groups += 1
            elif any(value is False for value in comparisons):
                reasons.append('conflicting_exact_duplicate_answers')
            else:
                reasons.append('duplicate_answer_equivalence_unknown')
        if any(not isinstance(a, str) or not a.strip() for _, a, _, _ in entries):
            reasons.append('missing_answer')
        reasons.extend(content_reasons(question))
        length = token_length(question)
        if length > max_question_tokens:
            reasons.append('question_token_limit')
        if not reasons and not gold_check(answer):
            reasons.append('gold_not_symbolically_parseable')
        row = {'id': key[:24], 'prompt_hash': key, 'question': question, 'answer': answer,
               'solution': '', 'source': 'spiral_reconstructed/' + aliases[0]['name'],
               'source_index': aliases[0]['row_index'], 'source_aliases': aliases,
               'question_tokens': length, 'evaluation_role': 'training_source_candidate',
               'subject': original.get('domain'), 'level': None}
        # Retain upstream annotations as metadata only; never use as difficulty filters.
        row['upstream_metadata'] = [{k: item[k] for k in ('difficulty', 'domain', 'source') if k in item}
                                    for _, _, _, item in entries]
        row['_reasons'] = reasons
        rows.append(row)
    if progress:
        progress({'phase': 'exact_and_content', 'raw_rows': sum(raw_counts.values()), 'unique_questions': len(rows)})
    all_questions = [r['question'] for r in protected] + [r['question'] for r in rows]
    offset = len(protected)
    clusters = _Clusters(len(all_questions))
    exact_protected = defaultdict(list)
    for i, row in enumerate(protected):
        exact_protected[normalized_prompt(row['question'])].append(i)
    for i, row in enumerate(rows, offset):
        for j in exact_protected.get(normalized_prompt(row['question']), []):
            clusters.join(i, j)
            row['_reasons'].append('heldout_exact_overlap')
    candidate_log = []
    identifiers = [r['id'] for r in protected + rows]
    for match in near_pairs(all_questions, offset):
        i, j = match.pop('left'), match.pop('right')
        if i < offset and j < offset:
            continue
        candidate_log.append(dict(match, left_id=identifiers[i], right_id=identifiers[j],
                                  reason='confirmed_near_duplicate' if match['confirmed'] else 'near_candidate_below_threshold'))
        if match['confirmed']:
            clusters.join(i, j)
    protected_roots = {clusters.find(i) for i in range(offset)}
    protected_matches = defaultdict(list)
    for i, reference in enumerate(protected):
        protected_matches[clusters.find(i)].append({'suite': reference['suite'], 'id': reference['id']})
    components = defaultdict(list)
    for i, row in enumerate(rows, offset):
        root = clusters.find(i)
        if root in protected_roots:
            row['heldout_matches'] = protected_matches[root]
        if root in protected_roots and 'heldout_exact_overlap' not in row['_reasons']:
            row['_reasons'].append('heldout_near_duplicate_cluster')
        components[root].append(row)
    eligible_clusters = []
    for component in components.values():
        cluster_id = digest(sorted(r['prompt_hash'] for r in component))[:24]
        eligible = []
        for row in component:
            row['cluster_id'] = cluster_id
            reasons = sorted(set(row.pop('_reasons')))
            if reasons:
                quarantine.append(dict(row, reasons=reasons))
            else:
                eligible.append(row)
        if eligible:
            eligible_clusters.append(eligible)
    selected, strata = proportional_validation(eligible_clusters, validation_n, seed)
    splits = {'train': [], 'val': []}
    for group in eligible_clusters:
        split = 'val' if group[0]['cluster_id'] in selected else 'train'
        for row in group:
            row['split'] = split
            row['evaluation_role'] = 'training' if split == 'train' else 'held_out_validation'
            splits[split].append(row)
    for records in splits.values():
        records.sort(key=lambda r: digest([seed, r['id']]))
    unique_reasons = Counter(reason for row in quarantine for reason in row['reasons'])
    raw_reasons = Counter()
    for row in quarantine:
        for reason in row['reasons']:
            raw_reasons[reason] += len(row['source_aliases'])
    audit = {'raw_source_counts': raw_counts, 'raw_rows': sum(raw_counts.values()),
             'exact_duplicate_extra_rows': duplicates, 'exact_unique_valid_questions': len(rows),
             'equivalent_answer_duplicate_groups': equivalent_duplicate_groups,
             'quarantined_records': len(quarantine),
             'quarantined_raw_rows': sum(len(r['source_aliases']) for r in quarantine),
             'filter_reason_counts_unique': dict(sorted(unique_reasons.items())),
             'filter_reason_counts_raw': dict(sorted(raw_reasons.items())),
             'filter_counts_overlap': True, 'eligible_unique_rows': sum(map(len, splits.values())),
             'split_counts': {k: len(v) for k, v in splits.items()},
             'source_membership_strata': strata, 'eligible_clusters': len(eligible_clusters),
             'near_candidates': len(candidate_log), 'confirmed_near_pairs': sum(r['confirmed'] for r in candidate_log),
             'heldout_counts': {k: len(v) for k, v in sorted(heldout.items())},
             'heldout_excluded_unique_by_suite': dict(sorted(Counter(suite for row in quarantine
                 for suite in {match['suite'] for match in row.get('heldout_matches', [])}).items())),
             'heldout_rows_sha256': {k: digest(v) for k, v in sorted(heldout.items())},
             'cjk_question_raw_counts': cjk_counts,
             'cjk_question_eligible_unique': sum(bool(re.search(r'[\u3400-\u9fff]', r['question']))
                                                for records in splits.values() for r in records),
             'language_policy': 'Project assumption: quarantine >=50 CJK characters AND >10% of non-whitespace characters; preserve other source text, no model language inference',
             'seed': seed, 'max_question_tokens': max_question_tokens, 'model_inference_executed': False}
    return splits, audit, quarantine, candidate_log


def write_prepared(out, result, sources, catalog_sha256, tokenizer_provenance):
    """Write a new immutable directory, compatible with data.prepared_split."""
    out = Path(out)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError('Output directory is not empty; preserve frozen data')
    splits, audit, quarantine, candidates = result
    manifest = {'schema': 'spiral-reconstructed-training-v1', 'seed': audit['seed'],
                'preparation_code_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'sources': [asdict(s) for s in sources], 'catalog_sha256': catalog_sha256,
                'tokenizer': tokenizer_provenance, 'audit': audit,
                'paper_source_parity': 'Named sources match; author filter, mixture weights and selected IDs unpublished',
                'mixture': 'Full eligible unique union, uniform over problem identities; no source oversampling or model difficulty filter',
                'upstream_split_policy': 'Omni-MATH upstream test is explicitly a project training source, never a project benchmark',
                'validation_policy': '1024 by default; stable hashed whole lexical clusters, Hamilton source-membership quotas',
                'epoch_definition': 'Two seeded attempted passes over frozen unique training IDs; log accepted prompts separately',
                'gold_policy': 'Boxed math_verify parse with no_fallback; symbolic result required; arbitrary plain prose rejected',
                'duplicate_answer_policy': 'Distinct spellings require bidirectional math_verify equivalence; unparseable comparison quarantined as unknown; all original answers retained in source_aliases',
                'language_quality_policy': {'provenance': 'Project English-input assumption, not a disclosed paper filter',
                    'cjk_range': 'U+3400..U+9FFF', 'minimum_cjk_characters': 50,
                    'strict_minimum_fraction_of_non_whitespace_characters': .1,
                    'logic': 'Both thresholds must hold; retain named characters in otherwise English puzzles'},
                'near_policy': {'candidate_retrieval': 'bottom-24 hashed 5-token shingles, >=3 anchors; >200-document anchors ignored for train/train',
                    'candidate_thresholds': {'shingle_jaccard': .8, 'sequence_ratio': .9, 'token_length_ratio': .8},
                    'confirmed_thresholds': {'shingle_jaccard': .8, 'sequence_ratio': .95},
                    'short_questions': '<20 lexical tokens receive exact-only deduplication',
                    'limits': 'Conservative lexical screening; incomplete retrieval and no semantic/paraphrase/pretraining contamination guarantee'},
                'split_hashes': {k: digest(v) for k, v in splits.items()},
                'split_ids': {k: [r['id'] for r in v] for k, v in splits.items()},
                'quarantine_sha256': digest(quarantine), 'near_candidates_sha256': digest(candidates)}
    out.mkdir(parents=True, exist_ok=True)
    for split, rows in splits.items():
        write_jsonl(out / f'{split}.jsonl', rows)
    write_jsonl(out / 'quarantine.jsonl', quarantine)
    write_jsonl(out / 'near-candidates.jsonl', candidates)
    (out / 'audit.json').write_text(json.dumps(audit, indent=2) + '\n')
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return manifest
