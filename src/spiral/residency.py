"""Blocking, phase-boundary learner storage movement; no training/optimizer logic.

Only eager dense tensors are supported. A failed transition poisons this helper;
the caller closes its actor and retains the last complete checkpoint. No fallback
or implicit GPU restoration is attempted after a deadline/error.
"""
from collections import defaultdict
from pathlib import Path, PurePosixPath
import hashlib
import os
import random
import re
import sys
import time


def _memory_number(value, label):
    if not re.fullmatch(r'[0-9]+',value):
        raise ValueError('Invalid nonnegative memory value: '+label)
    return int(value)


def _cgroup_path(value):
    if re.search(r'\\(?![0-7]{3})',value):raise ValueError('Malformed cgroup path escape')
    value=re.sub(r'\\([0-7]{3})',lambda match:chr(int(match[1],8)),value)
    path=PurePosixPath(value)
    if not path.is_absolute() or '..' in path.parts or '\x00' in value:
        raise ValueError('Invalid absolute cgroup path')
    return path


def _memory_cgroup(proc):
    memberships={}
    lines=(proc/'self/cgroup').read_text().splitlines()
    if not lines:raise ValueError('Missing cgroup membership')
    for line in lines:
        hierarchy,controllers,path=line.split(':',2)
        if not hierarchy.isdigit():raise ValueError('Malformed cgroup membership')
        kind=('v1' if 'memory' in controllers.split(',') else
              'v2' if hierarchy=='0' and not controllers else None)
        if kind:
            if kind in memberships:raise ValueError('Ambiguous memory cgroup membership')
            memberships[kind]=_cgroup_path(path)
    kind='v1' if 'v1' in memberships else 'v2' if 'v2' in memberships else None
    if kind is None:return None
    membership=memberships[kind];mounts=[]
    for line in (proc/'self/mountinfo').read_text().splitlines():
        fields=line.split();separator=fields.index('-')
        if separator<6 or len(fields)<separator+4:raise ValueError('Malformed mountinfo')
        filesystem=fields[separator+1];options=fields[separator+3].split(',')
        if not ((kind=='v2' and filesystem=='cgroup2') or
                (kind=='v1' and filesystem=='cgroup' and 'memory' in options)):continue
        root=_cgroup_path(fields[3]);mount=Path(str(_cgroup_path(fields[4])))
        if membership.is_relative_to(root):mounts.append((root,mount))
    complete=[(root,mount) for root,mount in mounts if root==PurePosixPath('/')]
    if not complete:
        raise ValueError('Memory cgroup mount missing or ancestors hidden by a subtree mount/namespace')
    root,mount=min(complete,key=lambda pair:(len(str(pair[1])),str(pair[1])))
    return kind,mount,mount.joinpath(*membership.relative_to(root).parts)


def _cgroup_headrooms(kind, mount, leaf):
    headrooms=[];finite_limits=[];directory=leaf
    while True:
        if kind=='v2':
            limit_file=directory/'memory.max';usage_file=directory/'memory.current'
            if not limit_file.exists() and not usage_file.exists():
                controllers=(directory/'cgroup.controllers').read_text().split()
                if 'memory' in controllers and directory!=mount:
                    raise ValueError('Memory controller files unexpectedly missing: '+str(directory))
                limit=None;usage=0
            else:
                value=limit_file.read_text().strip()
                limit=None if value=='max' else _memory_number(value,str(limit_file))
                usage=_memory_number(usage_file.read_text().strip(),str(usage_file))
        else:
            limit_file=directory/'memory.limit_in_bytes';usage_file=directory/'memory.usage_in_bytes'
            limit=_memory_number(limit_file.read_text().strip(),str(limit_file))
            usage=_memory_number(usage_file.read_text().strip(),str(usage_file))
            if limit>=sys.maxsize-(os.sysconf('SC_PAGE_SIZE')-1):limit=None
            if directory!=leaf:
                hierarchy=(directory/'memory.use_hierarchy').read_text().strip()
                if hierarchy not in ('0','1'):raise ValueError('Invalid memory.use_hierarchy')
                if hierarchy=='0':limit=None
        if limit is not None:
            finite_limits.append(limit);headrooms.append(max(0,limit-usage))
        if directory==mount:break
        directory=directory.parent
    return headrooms,finite_limits


def _slurm_memory_limit(environ):
    if not any(environ.get(key) for key in ('SLURM_JOB_ID','SLURM_JOBID',
               'SLURM_MEM_PER_NODE','SLURM_MEM_PER_CPU','SLURM_MEM_PER_GPU')):return None
    if environ.get('SLURM_MEM_PER_NODE'):
        megabytes=_memory_number(environ['SLURM_MEM_PER_NODE'],'SLURM_MEM_PER_NODE')
    elif environ.get('SLURM_MEM_PER_CPU') and environ.get('SLURM_CPUS_ON_NODE'):
        megabytes=(_memory_number(environ['SLURM_MEM_PER_CPU'],'SLURM_MEM_PER_CPU')*
                   _memory_number(environ['SLURM_CPUS_ON_NODE'],'SLURM_CPUS_ON_NODE'))
    else:
        raise ValueError('Cannot verify Slurm memory allocation: require SLURM_MEM_PER_NODE or '
                         'SLURM_MEM_PER_CPU with SLURM_CPUS_ON_NODE')
    if megabytes<=0:raise ValueError('Cannot verify a positive Slurm memory allocation')
    return megabytes*1024**2


def host_available_bytes(*, proc_root='/proc', environ=None):
    """Node availability bounded by remaining current/ancestor cgroup capacity.

    This is a point-in-time conservative preflight, not a memory reservation.
    No reclaimable cache or swap is added back to the cgroup's remaining RAM.
    Slurm requires a visible finite cgroup cap no larger than its declared
    per-node allocation; node-wide MemAvailable alone never verifies a job limit.
    """
    try:
        proc=Path(proc_root);environ=os.environ if environ is None else environ
        values=[line.split() for line in (proc/'meminfo').read_text().splitlines()
                if line.startswith('MemAvailable:')]
        if len(values)!=1 or len(values[0])!=3 or values[0][2]!='kB':
            raise ValueError('Missing or malformed MemAvailable')
        available=_memory_number(values[0][1],'MemAvailable')*1024
        allocation=_slurm_memory_limit(environ)
        group=_memory_cgroup(proc)
        headrooms,limits=_cgroup_headrooms(*group) if group else ([],[])
        if allocation is not None and (not limits or min(limits)>allocation):
            raise ValueError('Declared Slurm memory allocation has no verifiable finite cgroup cap')
        return min([available,*headrooms])
    except (OSError,ValueError) as error:
        raise RuntimeError('Cannot verify allocation-aware host memory for learner residency: '+str(error)) from error


def _storage_key(tensor):
    storage = tensor.untyped_storage()
    return (str(tensor.device), storage.data_ptr(), storage.nbytes(), storage._cdata)


def _tensor_entries(policy, optimizer):
    entries = list(policy.parameters()) + list(policy.buffers())
    def visit(value):
        import torch
        if isinstance(value, torch.Tensor): entries.append(value)
        elif isinstance(value, dict):
            for item in value.values(): visit(item)
        elif isinstance(value, (tuple, list)):
            for item in value: visit(item)
    for state in optimizer.state.values(): visit(state)
    return list({id(value): value for value in entries}.values())


def _move_storage(entries, destination):
    """Preserve aliases, offsets, strides and Tensor/Parameter objects exactly."""
    import torch
    grouped = defaultdict(list)
    for tensor in entries:
        if tensor.layout != torch.strided or tensor.grad_fn is not None or tensor.is_conj() or tensor.is_neg():
            raise ValueError('Residency supports only dense leaf tensors without conjugate/negative view flags')
        grouped[_storage_key(tensor)].append(tensor)
    replacements = []
    for members in grouped.values():
        first = members[0]; storage = first.untyped_storage()
        raw = torch.empty(0, dtype=torch.uint8, device=first.device).set_(storage, 0, (storage.nbytes(),), (1,))
        moved = raw.to(destination, non_blocking=False, copy=True)
        for tensor in members:
            view = torch.empty(0, dtype=tensor.dtype, device=destination).set_(
                moved.untyped_storage(), tensor.storage_offset(), tensor.size(), tensor.stride())
            replacements.append((tensor, view))
        del storage, raw, moved
    with torch.no_grad():
        for tensor, view in replacements:
            tensor.data = view


class LearnerResidency:
    def __init__(self, policy, optimizer, device, *, available_memory=host_available_bytes):
        import torch
        self.policy = policy; self.optimizer = optimizer; self.device = torch.device(device)
        if self.device.type not in ('cuda', 'cpu'):
            raise ValueError('Residency requires CUDA; CPU is supported only for simulated roundtrip tests')
        if self.device.type == 'cuda' and self.device.index is None:
            self.device = torch.device('cuda', torch.cuda.current_device())
        self.available_memory = available_memory
        self.phase = 'learner'; self.placements = None

    def _rng(self):
        import torch
        return (random.getstate(), torch.get_rng_state().clone(),
                torch.cuda.get_rng_state(self.device).clone() if self.device.type == 'cuda' else None)

    def _check_rng(self, before):
        import torch
        after = self._rng()
        if before[0] != after[0] or not torch.equal(before[1], after[1]) or (
                before[2] is not None and not torch.equal(before[2], after[2])):
            raise RuntimeError('Residency transfer unexpectedly changed RNG state')

    def _identities(self):
        return ([id(p) for p in self.policy.parameters()],
                [[id(p) for p in group['params']] for group in self.optimizer.param_groups],
                [id(p) for p in self.optimizer.state],
                [id(t) for t in _tensor_entries(self.policy, self.optimizer)])

    def _check_boundary(self):
        if any(p.grad is not None for p in self.policy.parameters()):
            raise RuntimeError('Clear every gradient before a residency transition; no live backward graph is allowed')
        parameters = {id(p) for p in self.policy.parameters()}
        if any(id(p) not in parameters for group in self.optimizer.param_groups for p in group['params']):
            raise RuntimeError('Optimizer refers to parameters outside the learner')

    def offload(self, check_deadline=lambda: None):
        import torch
        if self.phase != 'learner': raise RuntimeError('Learner offload requires the learner phase')
        check_deadline(); self._check_boundary()
        entries = _tensor_entries(self.policy, self.optimizer)
        cpu_steps = {id(state['step']) for state in self.optimizer.state.values()
                     if isinstance(state.get('step'), torch.Tensor) and state['step'].device.type == 'cpu'}
        moving = [t for t in entries if t.device == self.device and id(t) not in cpu_steps]
        if not moving: raise RuntimeError('No resident learner tensors to offload')
        groups = {_storage_key(t): t.untyped_storage().nbytes() for t in moving}
        required = sum(groups.values())
        available = self.available_memory()
        if available < 2 * required + 1024**3:
            raise RuntimeError('Insufficient verified host memory for learner plus sleeping actor')
        before_rng = self._rng(); before_ids = self._identities()
        self.placements = [(t, t.device, t.dtype, tuple(t.shape), tuple(t.stride()), t.storage_offset(), _storage_key(t)) for t in moving]
        started = time.monotonic()
        try:
            if self.device.type == 'cuda': torch.cuda.synchronize(self.device)
            _move_storage(moving, torch.device('cpu'))
            if self._identities() != before_ids: raise RuntimeError('Residency replaced parameter/optimizer tensor objects')
            self._validate_layout('cpu')
            self._check_rng(before_rng)
            if self.device.type == 'cuda': torch.cuda.empty_cache()
            self.phase = 'host'
            return dict(phase='learner_offloaded',transfer_seconds=time.monotonic()-started,
                        storage_bytes=required,host_available_before_bytes=available)
        except BaseException:
            self.phase = 'failed'; raise


    def _validate_layout(self, device_type=None):
        aliases = {}
        for tensor, device, dtype, shape, stride, offset, original_storage in self.placements:
            expected = device_type if device_type is not None else device.type
            if (tensor.device.type != expected or tensor.dtype != dtype or tuple(tensor.shape) != shape
                    or tuple(tensor.stride()) != stride or tensor.storage_offset() != offset):
                raise RuntimeError('Residency changed tensor device/dtype/layout')
            current = _storage_key(tensor)
            if aliases.setdefault(original_storage, current) != current:
                raise RuntimeError('Residency broke shared storage')

    def restore(self, *, actor_sleep_acknowledged, check_deadline=lambda: None):
        import torch
        if self.phase != 'host' or actor_sleep_acknowledged is not True:
            raise RuntimeError('Learner restore requires host residency and acknowledged actor sleep')
        check_deadline(); self._check_boundary()
        before_rng = self._rng(); before_ids = self._identities(); started = time.monotonic()
        try:
            by_device = defaultdict(list)
            for tensor, device, *_ in self.placements: by_device[device].append(tensor)
            for device, tensors in by_device.items(): _move_storage(tensors, device)
            if self.device.type == 'cuda': torch.cuda.synchronize(self.device)
            if self._identities() != before_ids: raise RuntimeError('Residency replaced parameter/optimizer tensor objects')
            self._validate_layout(); self._check_rng(before_rng)
            self.phase = 'learner'; self.placements = None
            return dict(phase='learner_restored',transfer_seconds=time.monotonic()-started)
        except BaseException:
            self.phase = 'failed'; raise

def state_fingerprint(policy, optimizer, check_deadline=lambda: None):
    """Hash values one tensor at a time, avoiding a full model host snapshot."""
    import torch
    h=hashlib.sha256()
    for tensor in _tensor_entries(policy,optimizer):
        check_deadline()
        h.update(str((str(tensor.dtype),tuple(tensor.shape),tuple(tensor.stride()),tensor.storage_offset())).encode())
        data=tensor.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy()
        h.update(memoryview(data))
        del data
    return h.hexdigest()


def audit_roundtrip(policy,optimizer,device,actor_factory,adapter,step,prompt_ids,check_deadline):
    """Allocated diagnostic only: two one-token probes, no optimizer or rollout."""
    import torch
    from .numerics import compare_probability_head
    residency=LearnerResidency(policy,optimizer,device)
    check_deadline()
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        logits=policy(input_ids=torch.tensor([prompt_ids],device=device),use_cache=False,logits_to_keep=1).logits[0,-1].float()
        learner=torch.log_softmax(logits,-1).cpu()
        del logits
    before=state_fingerprint(policy,optimizer,check_deadline)
    hashes={}
    for path in sorted(Path(adapter).iterdir()):
        if path.is_file():
            with path.open('rb') as stream:hashes[path.name]=hashlib.file_digest(stream,'sha256').hexdigest()
    actor=None
    report=dict(weights_buffers_optimizer_before_sha256=before,optimizer_steps=0,probe_output_tokens=2,
                residency_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    try:
        report['offload']=residency.offload(check_deadline)
        check_deadline();actor=actor_factory()
        check_deadline();actor.load(adapter,step)
        if actor.provenance.get('adapter_content_sha256')!=hashes or actor.provenance.get('adapter_step')!=step:
            raise RuntimeError('Diagnostic actor did not publish the exact frozen adapter')
        report['actor_runtime']=dict(actor.provenance)
        check_deadline();first=actor.probe(prompt_ids)
        check_deadline();actor.sleep()
        check_deadline();actor.wake()
        check_deadline();second=actor.probe(prompt_ids)
        if first!=second:raise RuntimeError('Actor sleep/wake probe changed')
        check_deadline();actor.sleep()
        report['restore']=residency.restore(actor_sleep_acknowledged=True,check_deadline=check_deadline)
        after=state_fingerprint(policy,optimizer,check_deadline)
        if before!=after:raise RuntimeError('Residency roundtrip changed weights, buffers or optimizer values')
        check_deadline()
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
            logits=policy(input_ids=torch.tensor([prompt_ids],device=device),use_cache=False,logits_to_keep=1).logits[0,-1].float()
            restored=torch.log_softmax(logits,-1).cpu();del logits
        if not torch.isfinite(restored).all():raise RuntimeError('Nonfinite restored learner probe')
        report.update(weights_buffers_optimizer_after_sha256=after,exact_tensor_roundtrip=True,sleep_wake_probe_equal=True,
                      learner_probe_exact=torch.equal(learner,restored),
                      learner_probe_max_logprob_delta=float((learner-restored).abs().max()),
                      learner_probe_greedy_match=int(learner.argmax())==int(restored.argmax()),
                      actor_learner_probability_comparison=compare_probability_head(first['logprobs'],learner.tolist()))
        return report
    finally:
        if actor:actor.close()
