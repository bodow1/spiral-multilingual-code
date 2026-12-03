"""One explicit training contract; unknown research settings cannot silently default."""
from dataclasses import asdict, dataclass, fields
import json
import math
from pathlib import Path
import re
from .objective import validate_geometry


@dataclass(frozen=True)
class TrainConfig:
    profile: str
    model: str
    revision: str | None
    condition: str
    seed: int
    n_search: int
    n_subsets: int
    subset_size: int
    n_aggregate: int
    search_tokens: int
    aggregate_tokens: int
    max_question_tokens: int
    batch_size: int
    epochs: int
    max_updates: int | None
    max_attempts_per_batch: int
    lr: float
    lora_rank: int
    lora_alpha: int | None
    lora_targets: list[str] | None
    dtype: str | None
    attention: str | None
    adam_betas: list[float] | None
    adam_epsilon: float | None
    weight_decay: float | None
    target_search_length: int | None
    target_aggregate_length: int | None
    length_equality: str | None
    subset_order: str | None
    truncation: str | None
    acceptance: str | None
    epoch_definition: str | None
    verifier: str | None
    data_protocol: str
    data_manifest_sha256: str | None
    provenance: dict[str, str]
    max_attempted_problems: int | None = None

    @classmethod
    def load(cls, path):
        payload = json.loads(Path(path).read_text())
        return cls(**payload)

    def to_dict(self):
        payload=asdict(self)
        if self.max_attempted_problems is None:
            payload.pop('max_attempted_problems')
        return payload

    def validate(self, *, allow_unbound_data=False):
        errors = []
        required = {f.name for f in fields(self)} - {'max_updates', 'provenance', 'max_attempted_problems'}
        for name in sorted(required):
            if getattr(self, name) is None and not (name == 'data_manifest_sha256' and allow_unbound_data):
                errors.append(f'{name}: unresolved; supply an explicitly sourced value')
            category = self.provenance.get(name)
            if category not in ('paper', 'backend-current', 'author-confirmed', 'adaptation'):
                errors.append(f'{name}: missing/unknown provenance')
        if self.profile not in ('smoke', 'paper-aligned', 'adapted'):
            errors.append('Invalid profile')
        if not self.revision or not re.fullmatch(r'[0-9a-f]{40}', self.revision):
            errors.append('Model revision must be an exact 40-character commit')
        if self.condition not in ('english', 'mixed') or (self.condition == 'mixed' and self.n_search % 2):
            errors.append('Invalid language condition/geometry')
        try:
            validate_geometry(self.n_search, self.n_subsets, self.subset_size, self.n_aggregate)
        except ValueError as e:
            errors.append(str(e))
        for name in ('seed', 'n_search', 'n_subsets', 'subset_size', 'n_aggregate',
                     'search_tokens', 'aggregate_tokens', 'max_question_tokens', 'batch_size',
                     'epochs', 'max_attempts_per_batch', 'lora_rank'):
            value = getattr(self, name)
            if type(value) is not int or value < (0 if name == 'seed' else 1):
                errors.append(f'{name}: invalid integer')
        if self.max_updates is not None and (type(self.max_updates) is not int or self.max_updates < 1):
            errors.append('max_updates must be positive or null')
        if self.max_attempted_problems is not None:
            if type(self.max_attempted_problems) is not int or self.max_attempted_problems<1:
                errors.append('max_attempted_problems must be a positive integer or null')
            if self.epoch_definition!='attempted_passes' or self.max_updates is not None:
                errors.append('max_attempted_problems requires attempted_passes and max_updates=null')
            if self.provenance.get('max_attempted_problems')!='adaptation':
                errors.append('max_attempted_problems requires explicit adaptation provenance')
        if isinstance(self.max_attempts_per_batch, int) and self.max_attempts_per_batch < self.batch_size:
            errors.append('Attempt limit cannot be smaller than effective batch size')
        for name in ('lr', 'adam_epsilon'):
            value = getattr(self, name)
            if value is not None and (not math.isfinite(value) or value <= 0):
                errors.append(f'{name}: must be finite and positive')
        if self.adam_betas is not None and (len(self.adam_betas) != 2 or any(not 0 <= v < 1 for v in self.adam_betas)):
            errors.append('Invalid Adam betas')
        if self.weight_decay is not None and (not math.isfinite(self.weight_decay) or self.weight_decay < 0):
            errors.append('Invalid weight decay')
        if self.lora_alpha is not None and (type(self.lora_alpha) is not int or self.lora_alpha < 1):
            errors.append('Invalid LoRA alpha')
        if self.lora_targets is not None and (not self.lora_targets or any(not isinstance(t, str) or not t for t in self.lora_targets)):
            errors.append('Explicit LoRA targets required')
        for target, cap in ((self.target_search_length, self.search_tokens), (self.target_aggregate_length, self.aggregate_tokens)):
            if target is not None and (type(target) is not int or not 0 < target < cap):
                errors.append('Length target must be positive and below generation cap')
        choices = {'dtype': ('float32', 'bfloat16'), 'length_equality': ('retain', 'suppress'),
                   'subset_order': ('index', 'shuffle'), 'truncation': ('retain',),
                   'attention': ('eager', 'sdpa'),
                   'acceptance': ('post_length_gate',), 'epoch_definition': ('attempted_passes', 'accepted_passes'),
                   'verifier': ('math_verify', 'basic')}
        for name, allowed in choices.items():
            value = getattr(self, name)
            if value is not None and value not in allowed:
                errors.append(f'{name}: unsupported policy')
        if self.data_manifest_sha256 is not None and (
                not isinstance(self.data_manifest_sha256, str)
                or not re.fullmatch(r'[0-9a-f]{64}', self.data_manifest_sha256)):
            errors.append('Invalid manifest SHA-256')
        if errors:
            raise ValueError('\n'.join(errors))

    @property
    def token_ceiling_per_attempt(self):
        return self.n_search * self.search_tokens + self.n_subsets * self.n_aggregate * self.aggregate_tokens
