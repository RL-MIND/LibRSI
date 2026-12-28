"""A declared, process-safe queue for V2 runs sharing inference or training GPUs.

Undeclared runs use one lease. Verified single-GPU deployments lock each GPU
and endpoint separately. Explicit suite lanes use independent Student
endpoint leases and a separate shared training resource lock.
The OS releases the lease after a crash; subprocess children inherit it.
"""
import fcntl
import os
import socket
import threading
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path

from common import digest, write_json
from controller.assistance_protocol import use_session_engine

_guard = threading.RLock()
_held = {}


def endpoint_key(value):
    """Canonicalize common URL aliases before assigning an exclusive service lane."""
    from urllib.parse import urlsplit
    parsed = urlsplit(value)
    if (parsed.scheme not in ('http','https') or not parsed.hostname
            or parsed.username or parsed.password or parsed.query or parsed.fragment):
        raise ValueError('Student endpoint must be an HTTP(S) service URL without credentials/query')
    host = parsed.hostname.lower().rstrip('.')
    if host in ('localhost','::1'):host = '127.0.0.1'
    return (parsed.scheme,host,parsed.port or (443 if parsed.scheme=='https' else 80),parsed.path.rstrip('/'))


def resource_scope():
    """Only a live, isolated suite lane may opt out of the default queue."""
    raw = os.environ.get('RSI_SUITE_LANE_SPEC')
    if not raw:
        return None
    from common import read_json
    from project_paths import output_path
    from controller.seed_service import alive
    spec = read_json(output_path(raw, label='suite resource specification'))
    if spec.get('schema_version') == 2:
        # Endpoint isolation is declared by the suite; training is separately
        # serialized. Teacher requests take a shared read lease on that lock.
        if (not alive(spec['owner'])
                or os.environ.get('DECICO_RSI_API_BASE') != spec.get('student_endpoint')
                or os.environ.get('DECICO_RSI_TRAIN_LOCK') != spec.get('training_lock')
                or not isinstance(spec.get('seed'), int)):
            raise ValueError('Invalid or stale BFCL suite resource specification')
        output_path(spec['training_lock'], label='suite training lease')
        return {'student_endpoint': endpoint_key(spec['student_endpoint'])}
    lane = spec['lane']
    if (spec.get('schema_version') != 1 or not alive(spec['owner'])
            or lane['student_uuid'] == lane['training_uuid']
            or os.environ.get('DECICO_RSI_API_BASE') != spec['student_endpoint']
            or os.environ.get('DECICO_RSI_TRAIN_GPU') != str(lane['training_gpu'])
            or os.environ.get('CUDA_VISIBLE_DEVICES') not in
                (str(lane['training_gpu']), lane['training_uuid'])):
        raise ValueError('Invalid or stale isolated suite resource specification')
    return {'student_gpu_uuid': lane['student_uuid'],
            'training_gpu_uuid': lane['training_uuid']}


def _inherited_descriptor(path):
    """Recognize only a live descriptor for this exact resource lock file.

The nonblocking flock succeeds for the inherited open-file description. It
also ensures that a stale, unlocked descriptor cannot bypass resource locking.
Never unlock it here: that would release the parent's shared lease as well.
    """
    raw = os.environ.get('RSI_SERVICE_LOCK_FD')
    if raw is None:
        return None
    try:
        descriptor = int(raw)
        actual, expected = os.fstat(descriptor), path.stat()
        if (actual.st_dev, actual.st_ino) != (expected.st_dev, expected.st_ino):
            return None
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return descriptor
    except (ValueError, OSError):
        return None


@contextmanager
def service_lease(config, output=None):
    if not use_session_engine(config):
        yield {'mode': 'legacy', 'resource_wait_seconds': 0.0}
        return
    if os.environ.get('DECICO_RSI_SINGLE_GPU_SPEC'):
        if os.environ.get('RSI_SUITE_LANE_SPEC'):
            raise ValueError('Cannot combine suite and single-GPU resource declarations')
        from controller.single_gpu_scope import resources
        from controller.resource_locks import resource_lease
        with resource_lease(resources(config), output) as record:
            yield record
        return
    from project_paths import RUNTIME_ROOT, RESOURCE_ROOT, output_path
    root = output_path(RESOURCE_ROOT / 'resource-locks')
    root.mkdir(parents=True, exist_ok=True)
    scope = resource_scope()
    key = socket.gethostname() if scope is None else [socket.gethostname(), scope]
    path = output_path(root / (digest(key)[:20] + '.lock'), label='service lock')
    admission_path = output_path(root / (digest(socket.gethostname())[:20] + '.lock'))
    identity = str(path)
    queued_at = time.monotonic()
    with _guard:
        if identity in _held:
            yield _held[identity][1]
            return
        record = {'mode': 'exclusive_project_queue' if scope is None else 'exclusive_suite_lane',
                  'resource_scope': scope, 'path': str(path), 'host': socket.gethostname(),
                  'pid': os.getpid(), 'status': 'waiting', 'resource_wait_seconds': 0.0,
                  'output': str(Path(output).resolve()) if output is not None else None}
        marker = Path(output) / 'service-lease.json' if output is not None else None
        if marker:
            write_json(marker, record)
        started = queued_at
        with ExitStack() as stack:
            if scope is not None:
                # Normal runs hold this same lock exclusively. Independent
                # suite lanes share admission, then lock only their own lane.
                admission = stack.enter_context(admission_path.open('a+'))
                fcntl.flock(admission, fcntl.LOCK_SH)
            descriptor = _inherited_descriptor(path)
            inherited = descriptor is not None
            if not inherited:
                handle = stack.enter_context(path.open('a+'))
                descriptor = handle.fileno()
                fcntl.flock(descriptor, fcntl.LOCK_EX)
            os.set_inheritable(descriptor, True)
            record.update(status='active', inherited=inherited,
                          resource_wait_seconds=0.0 if inherited else time.monotonic() - started)
            if marker:
                write_json(marker, record)
            _held[identity] = (descriptor, record)
            prior = os.environ.get('RSI_SERVICE_LOCK_FD')
            os.environ['RSI_SERVICE_LOCK_FD'] = str(descriptor)
            active = time.monotonic()
            try:
                yield record
            finally:
                record.update(status='released', active_wall_seconds=time.monotonic() - active)
                if marker:
                    write_json(marker, record)
                _held.pop(identity)
                if prior is None:
                    os.environ.pop('RSI_SERVICE_LOCK_FD', None)
                else:
                    os.environ['RSI_SERVICE_LOCK_FD'] = prior
                # No explicit LOCK_UN: live children must retain inherited locks.
