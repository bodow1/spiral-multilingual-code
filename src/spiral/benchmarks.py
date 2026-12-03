"""Pinned public benchmark data; preparation never performs model inference."""
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path, PurePosixPath
import re

from .data import digest, normalized_prompt, read_jsonl, record, write_jsonl


@dataclass(frozen=True)
class BenchmarkSource:
    name: str
    dataset_id: str
    revision: str
    filename: str
    file_sha256: str
    upstream_split: str
    expected_rows: int
    source_index_field: str | None
    answer_min: int
    answer_max: int | None
    license: str

    def validate(self):
        if not re.fullmatch(r'[a-z][a-z0-9_-]*', self.name):
            raise ValueError('Invalid benchmark name')
        if not re.fullmatch(r'[\w.-]+/[\w.-]+', self.dataset_id):
            raise ValueError('Expected a public Hub dataset ID')
        if not re.fullmatch(r'[0-9a-f]{40}', self.revision) or not re.fullmatch(r'[0-9a-f]{64}', self.file_sha256):
            raise ValueError('Benchmark commit and file SHA-256 must be pinned')
        path = PurePosixPath(self.filename)
        if path.is_absolute() or '..' in path.parts or path.suffix != '.parquet':
            raise ValueError('Expected a safe relative Parquet path')
        if type(self.expected_rows) is not int or self.expected_rows < 1 or not self.upstream_split or not self.license:
            raise ValueError('Missing count, upstream split or license')
        if self.source_index_field is not None and (not isinstance(self.source_index_field, str) or not self.source_index_field):
            raise ValueError('Invalid source index field')
        if type(self.answer_min) is not int or (self.answer_max is not None and
                (type(self.answer_max) is not int or self.answer_max < self.answer_min)):
            raise ValueError('Invalid integer-answer range')


def load_catalog(path):
    payload = json.loads(Path(path).read_text())
    if payload.get('schema') != 'spiral-benchmark-sources-v1':
        raise ValueError('Unknown benchmark source catalog')
    sources = [BenchmarkSource(**item) for item in payload['sources']]
    for source in sources:
        source.validate()
    if not sources or len({s.name for s in sources}) != len(sources):
        raise ValueError('Benchmark names must be nonempty and unique')
    return sources


def download_benchmark(source, cache_dir=None, offline=False):
    """Read data-only Parquet; never import or execute a dataset repository."""
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq
    source.validate()
    path = Path(hf_hub_download(source.dataset_id, source.filename, repo_type='dataset',
                revision=source.revision, token=False, cache_dir=cache_dir, local_files_only=offline))
    if hashlib.sha256(path.read_bytes()).hexdigest() != source.file_sha256:
        raise ValueError(f'{source.name}: source Parquet hash mismatch')
    return pq.read_table(path).to_pylist()


def prepare_suite(sources, datasets, references, out, catalog_sha256, reference_manifest_sha256):
    """Keep every source row as test; reject duplicates/leakage without editing training data."""
    out = Path(out)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError('Benchmark output is not empty; preserve its frozen manifest')
    if not re.fullmatch(r'[0-9a-f]{64}', catalog_sha256):
        raise ValueError('Source catalog SHA-256 must be explicit')
    if not re.fullmatch(r'[0-9a-f]{64}', reference_manifest_sha256):
        raise ValueError('Training/validation reference manifest SHA-256 must be explicit')
    if set(references) != {'train', 'val'}:
        raise ValueError('Both existing train and validation references are required')
    reference_hashes = {}
    for split, rows in references.items():
        if not rows or any(r.get('split') != split or r.get('evaluation_role') == 'held_out_benchmark' for r in rows):
            raise ValueError('Leakage references must contain only their declared train/val split')
        reference_hashes[split] = {normalized_prompt(r['question']) for r in rows}
    names = [s.name for s in sources]
    if not names or len(set(names)) != len(names) or set(datasets) != set(names):
        raise ValueError('Expected one distinct source and raw dataset per benchmark')
    prepared, metadata, seen = {}, {}, {}
    for source in sources:
        source.validate()
        raw = datasets[source.name]
        if len(raw) != source.expected_rows:
            raise ValueError(f'{source.name}: source row count differs from frozen catalog')
        rows, source_ids = [], set()
        for index, item in enumerate(raw):
            answer = item.get('answer')
            if type(answer) is not int or answer < source.answer_min or (
                    source.answer_max is not None and answer > source.answer_max):
                raise ValueError(f'{source.name}: invalid integer answer at source row {index}')
            source_id = item.get(source.source_index_field) if source.source_index_field else index
            if type(source_id) is not int or source_id in source_ids:
                raise ValueError(f'{source.name}: missing/duplicate integer source ID')
            source_ids.add(source_id)
            row = record(dict(item, answer=str(answer)),
                         f'benchmark:{source.dataset_id}@{source.revision}/{source.upstream_split}', source_id)
            key = normalized_prompt(row['question'])
            if key in seen:
                raise ValueError(f'Duplicate benchmark question: {seen[key]} and {source.name}:{source_id}')
            for split, hashes in reference_hashes.items():
                if key in hashes:
                    raise ValueError(f'{source.name}:{source_id} overlaps {split}; no split was rewritten')
            seen[key] = f'{source.name}:{source_id}'
            row.update(split='test', evaluation_role='held_out_benchmark', benchmark=source.name)
            rows.append(row)
        prepared[source.name] = rows
        metadata[source.name] = dict(source=asdict(source), n=len(rows), output_file=source.name + '.jsonl',
                    split='test', rows_sha256=digest(rows), ids=[r['id'] for r in rows])
    manifest = {'schema': 'spiral-benchmark-suite-v1', 'role': 'held_out_evaluation_only',
                'catalog_sha256': catalog_sha256, 'benchmarks': metadata,
                'reference_manifest_sha256': reference_manifest_sha256,
                'reference_split_hashes': {k: digest(v) for k, v in references.items()},
                'overlap_check': {'normalization': 'NFKC + casefold + whitespace removal',
                    'train_overlap': 0, 'val_overlap': 0, 'within_or_between_benchmark_duplicates': 0,
                    'limits': 'Textual duplicates only; semantic overlap and pretraining exposure remain unknown'},
                'paper_source_parity': 'Benchmark names match; exact author dataset revisions/IDs were not published',
                'model_inference_executed': False}
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in prepared.items():
        write_jsonl(out / (name + '.jsonl'), rows)
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return manifest


def prepared_benchmark(path, manifest_sha256):
    """Verify a separately pinned evaluation manifest without replacing the training-data contract."""
    path = Path(path)
    manifest_path = path.parent / 'manifest.json'
    if not re.fullmatch(r'[0-9a-f]{64}', manifest_sha256) or not manifest_path.is_file() or (
            hashlib.sha256(manifest_path.read_bytes()).hexdigest() != manifest_sha256):
        raise ValueError('Benchmark manifest missing or differs from explicit SHA-256')
    manifest = json.loads(manifest_path.read_text())
    if manifest.get('schema') != 'spiral-benchmark-suite-v1' or manifest.get('role') != 'held_out_evaluation_only':
        raise ValueError('Not a held-out benchmark suite')
    matches = [(name, meta) for name, meta in manifest['benchmarks'].items() if meta['output_file'] == path.name]
    if len(matches) != 1:
        raise ValueError('Data filename is not a unique member of the pinned benchmark suite')
    name, meta = matches[0]
    rows = read_jsonl(path)
    if not rows or len(rows) != meta['n'] or digest(rows) != meta['rows_sha256'] or (
            [r['id'] for r in rows] != meta['ids']):
        raise ValueError('Benchmark rows differ from frozen manifest')
    if any(r.get('split') != 'test' or r.get('evaluation_role') != 'held_out_benchmark' or
           r.get('benchmark') != name for r in rows):
        raise ValueError('Benchmark rows must remain held-out test data')
    return rows, dict(meta, reference_manifest_sha256=manifest['reference_manifest_sha256'])
