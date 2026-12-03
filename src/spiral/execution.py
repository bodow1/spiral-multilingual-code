"""Operational context checks for Slurm and explicitly declared standalone EC2.

These checks are not authorization, a security boundary, or a spending limiter.
EC2 requires independent account/instance verification and timed OS shutdown.
Importing this module and probing declarations never contact the network. Only
``require_execution_context`` can make the two fixed IMDSv2 requests; it neither
queries IAM endpoints nor logs/returns the metadata token or full document.
Execution provenance belongs in telemetry, never scientific/cache identities.
"""
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import http.client
import json
import os
import re
import socket
import threading
import time


IMDS_HOST = '169.254.169.254'
IMDS_TIMEOUT_SECONDS = 2.0
IMDS_TOTAL_BUDGET_SECONDS = 4.0
TOKEN_LIMIT = 4096
DOCUMENT_LIMIT = 16384
EC2_MODE = 'SPIRAL_EXECUTION_CONTEXT'
EC2_INSTANCE = 'SPIRAL_EC2_INSTANCE_ID'
EC2_REGION = 'SPIRAL_EC2_REGION'
EC2_DEADLINE = 'SPIRAL_EC2_DEADLINE_UTC'


def _utc_now():
    return datetime.now(timezone.utc)


def _utc_text(value):
    return value.astimezone(timezone.utc).isoformat().replace('+00:00', 'Z')


def _deadline(value):
    if not isinstance(value, str) or not re.fullmatch(
            r'\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?(?:Z|\+00:00)', value):
        raise ValueError('EC2 deadline must be an explicit UTC ISO8601 timestamp')
    try:
        return datetime.fromisoformat(value.replace('Z', '+00:00'))
    except ValueError:
        raise ValueError('EC2 deadline must be a valid UTC timestamp') from None


def _check_deadline(deadline):
    remaining = (deadline - _utc_now()).total_seconds()
    if remaining <= 0:
        raise ValueError('EC2 execution deadline has expired; new GPU work is forbidden')
    return remaining


def _cpu_capacity(environ, slurm=False):
    affinity = None
    if hasattr(os, 'sched_getaffinity'):
        try:
            affinity = len(os.sched_getaffinity(0)) or None
        except (OSError, NotImplementedError):
            pass
    if slurm and 'SLURM_CPUS_PER_TASK' in environ:
        raw = environ['SLURM_CPUS_PER_TASK']
        if not isinstance(raw, str) or not re.fullmatch(r'[1-9][0-9]*', raw):
            raise ValueError('Slurm allocation has an invalid SLURM_CPUS_PER_TASK')
        requested = int(raw)
        return min(requested, affinity) if affinity is not None else requested
    return affinity or os.cpu_count() or 1


@dataclass(frozen=True)
class ExecutionContext:
    kind: str
    run_id: str
    cpus: int
    verified_at_utc: str
    instance_id: str | None = None
    region: str | None = None
    deadline_utc: str | None = None
    instance_type: str | None = None

    def as_dict(self):
        """A safe snapshot for invocation telemetry, not evidence of current expiry."""
        return asdict(self)

    def check_deadline(self):
        """Network-free fresh expiry check; return remaining seconds or None.

        Call at work boundaries even if retaining this context object. This
        does not interrupt work already running or replace timed OS shutdown.
        """
        return _check_deadline(_deadline(self.deadline_utc)) if self.deadline_utc is not None else None


def execution_context_declared(environ=None):
    """Network-free declaration probe, not validation or permission to run.

    A partial explicit EC2 declaration returns True so actual execution reaches
    the strict verifier and reports its missing fields. Plans should not invoke
    the verifier merely because a declaration exists.
    """
    environ = os.environ if environ is None else environ
    return bool(environ.get('SLURM_JOB_ID')) or environ.get(EC2_MODE) == 'ec2'


def _metadata_request(method, path, headers, limit, budget_end):
    """Fixed-host HTTP without urllib proxies, redirects, retries or credentials."""
    remaining = budget_end - time.monotonic()
    if remaining <= 0:
        raise ValueError('EC2 IMDSv2 verification time budget exceeded')
    connection, timer = None, None
    expired = False

    def expire():
        nonlocal expired
        expired = True
        try:
            if connection.sock is not None:
                connection.sock.shutdown(socket.SHUT_RDWR)
        except (OSError, AttributeError):
            pass
        try:
            connection.close()
        except Exception:
            pass

    try:
        connection = http.client.HTTPConnection(IMDS_HOST, timeout=min(IMDS_TIMEOUT_SECONDS, remaining))
        connection.set_debuglevel(0)
        timer = threading.Timer(remaining, expire)
        timer.daemon = True
        timer.start()
        connection.request(method, path, body=b'' if method == 'PUT' else None, headers=headers)
        response = connection.getresponse()
        if response.status != 200:
            raise ValueError('Unexpected metadata HTTP status')
        payload = response.read(limit + 1)
        if len(payload) > limit:
            raise ValueError('Metadata response exceeded its size limit')
        if expired or time.monotonic() >= budget_end:
            raise ValueError('Metadata verification time budget exceeded')
        return payload
    except Exception:
        # Never interpolate response bodies, token-bearing headers or arbitrary
        # transport exception text, and never expose a chained token exception.
        raise ValueError('EC2 IMDSv2 verification failed (transport, status, size or timeout)') from None
    finally:
        if timer is not None:
            timer.cancel()
        if connection is not None:
            try:
                connection.close()
            except Exception:
                pass


def _verify_ec2(instance_id, region, deadline):
    budget_end = time.monotonic() + min(IMDS_TOTAL_BUDGET_SECONDS, _check_deadline(deadline))
    token_bytes = _metadata_request('PUT', '/latest/api/token',
        {'X-aws-ec2-metadata-token-ttl-seconds': '60'}, TOKEN_LIMIT, budget_end)
    if not token_bytes or any(byte < 33 or byte > 126 for byte in token_bytes):
        raise ValueError('EC2 IMDSv2 returned an invalid token')
    _check_deadline(deadline)
    token = token_bytes.decode('ascii')
    document_bytes = _metadata_request('GET', '/latest/dynamic/instance-identity/document',
        {'X-aws-ec2-metadata-token': token}, DOCUMENT_LIMIT, budget_end)
    del token, token_bytes
    try:
        document = json.loads(document_bytes)
    except (ValueError, UnicodeError):
        raise ValueError('EC2 IMDSv2 returned an invalid identity document') from None
    if not isinstance(document, dict) or document.get('instanceId') != instance_id or document.get('region') != region:
        raise ValueError('EC2 instance identity does not match the explicit instance ID and region')
    instance_type = document.get('instanceType')
    if instance_type is not None and (not isinstance(instance_type, str) or
                                     not re.fullmatch(r'[a-z0-9][a-z0-9.-]{0,63}', instance_type)):
        raise ValueError('EC2 identity document has an invalid instance type')
    _check_deadline(deadline)
    return instance_type


def require_execution_context(environ=None):
    """Require the existing Slurm allocation declaration or verified EC2 identity.

    Slurm: SLURM_JOB_ID, optionally SLURM_CPUS_PER_TASK; no IMDS access.
    EC2: SPIRAL_EXECUTION_CONTEXT=ec2 plus SPIRAL_EC2_INSTANCE_ID,
    SPIRAL_EC2_REGION and SPIRAL_EC2_DEADLINE_UTC. Every call verifies identity
    anew and checks the deadline before and after metadata access. No cache.
    """
    environ = os.environ if environ is None else environ
    mode, job_id = environ.get(EC2_MODE), environ.get('SLURM_JOB_ID')
    if mode not in (None, '', 'slurm', 'ec2'):
        raise ValueError('Unknown execution context; require a Slurm allocation or explicit verified EC2')
    if job_id:
        if mode == 'ec2':
            raise ValueError('Conflicting Slurm allocation and standalone EC2 declarations')
        if not isinstance(job_id, str) or not re.fullmatch(r'[A-Za-z0-9_.-]{1,128}', job_id):
            raise ValueError('Slurm allocation has an invalid job ID')
        return ExecutionContext(kind='slurm', run_id=job_id, cpus=_cpu_capacity(environ, slurm=True),
                                verified_at_utc=_utc_text(_utc_now()))
    if mode != 'ec2':
        raise ValueError('A Slurm allocation or explicit verified EC2 execution context is required')
    instance_id, region, value = (environ.get(key) for key in (EC2_INSTANCE, EC2_REGION, EC2_DEADLINE))
    if not isinstance(instance_id, str) or not re.fullmatch(r'i-(?:[0-9a-f]{8}|[0-9a-f]{17})', instance_id):
        raise ValueError('EC2 requires an explicit valid expected instance ID')
    if not isinstance(region, str) or len(region) > 64 or not re.fullmatch(r'[a-z]{2}(?:-[a-z0-9]+)+-[0-9]+', region):
        raise ValueError('EC2 requires an explicit valid expected region')
    deadline = _deadline(value)
    _check_deadline(deadline)
    instance_type = _verify_ec2(instance_id, region, deadline)
    context = ExecutionContext(kind='ec2', run_id=instance_id, cpus=_cpu_capacity(environ),
        verified_at_utc=_utc_text(_utc_now()), instance_id=instance_id, region=region,
        deadline_utc=_utc_text(deadline), instance_type=instance_type)
    context.check_deadline()
    return context
