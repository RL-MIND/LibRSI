"""Shared endpoint admission and durable quarantine for ambiguous generations.

Use the checkout resource namespace, shared by its private execution copies.
Clearing requires a live, newly started project-owned service, never a timer.
"""
from contextlib import contextmanager, ExitStack
import hashlib
import json
import os
from pathlib import Path
import time
import threading
import uuid
from urllib.parse import urlsplit

from common import read_json, write_json
from infra import InfraError, EndpointQuarantined
from project_paths import RESOURCE_ROOT, output_path

DEFAULTS = {'read_seconds': 600.0, 'connect_seconds': 30.0,
            'generation_seconds': 1800.0, 'queue_seconds': 1800.0,
            'student_inflight': 8, 'teacher_inflight': 8}
_request_local = threading.local()


def owned_slot(endpoint):
    """Identify this thread's active request, even with many in-process clients."""
    slot = getattr(_request_local, 'slot', None)
    if not slot or slot['key'] != endpoint_key(endpoint):
        raise ValueError('Cancellation requires the current request admission slot')
    marker = read_json(slot['path'])
    if marker.get('token') != slot['token'] or marker['owner']['pid'] != os.getpid():
        raise ValueError('Current admission slot ownership changed')
    return slot, marker


def generation_heartbeat(endpoint):
    """Record observable progress for a request holding an admission slot."""
    if getattr(_request_local, 'slot', None) is None:
        return
    root, key = _root(), endpoint_key(endpoint)
    with _metadata(root, key):
        slot, marker = owned_slot(endpoint)
        marker['generation_progress_at'] = time.time()
        write_json(slot['path'], marker)


def current():
    # Source-sealed, identical for improve, both selection sides, and audit.
    value = dict(DEFAULTS)
    from modeling.reliability_protocol import current as reliability
    protocol = reliability()
    if protocol:
        value.update(student_inflight=1, generation_wall_seconds=protocol['generation_wall_seconds'])
    return value


def endpoint_key(endpoint):
    url = urlsplit(endpoint)
    host = (url.hostname or '').lower().rstrip('.')
    if host in ('localhost', '::1'):
        host = '127.0.0.1'
    identity = [url.scheme, host, url.port or (443 if url.scheme == 'https' else 80),
                url.path.rstrip('/')]
    return hashlib.sha256(json.dumps(identity).encode()).hexdigest()[:24]


def _root():
    root = output_path(RESOURCE_ROOT / 'http-admission')
    root.mkdir(parents=True, exist_ok=True)
    return root


@contextmanager
def _metadata(root, key):
    import fcntl
    with (root / (key + '.metadata.lock')).open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def _block(root, key, endpoint, role, exc):
    event = {'endpoint': endpoint, 'role': role, 'error_type': type(exc).__name__,
             'error': str(exc), 'time': time.time(),
             'boot_id': Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
             'boot_seconds': float(Path('/proc/uptime').read_text().split()[0]),
             'trace': getattr(exc, 'rsi_transport_trace', None),
             'generation_may_have_executed': True, 'usage_unknown': True,
             'required_action': 'inspect evidence and restart only the owned service; then clear with its new receipt'}
    path = root / (key + '.blocked.json')
    doc = read_json(path) if path.exists() else {'endpoint': endpoint, 'events': []}
    doc['events'].append(event)
    write_json(path, doc)


def quarantine(endpoint, role, exc):
    root, key = _root(), endpoint_key(endpoint)
    with _metadata(root, key):
        _block(root, key, endpoint, role, exc)


@contextmanager
def request_slot(endpoint, role):
    import fcntl
    if role not in ('student', 'teacher'):
        raise ValueError('Unknown HTTP role')
    if getattr(_request_local, 'slot', None) is not None:
        raise ValueError('Nested endpoint admission is unsupported')
    root, key, cfg = _root(), endpoint_key(endpoint), current()
    blocked = root / (key + '.blocked.json')
    deadline = time.monotonic() + cfg['queue_seconds']
    handle = None
    claimed = False
    try:
        while not claimed:
            # Claim and cancellation barrier share one metadata transaction.
            # Existing generations may finish; new generations wait for drain.
            with _metadata(root, key):
                from controller.seed_service import identity, alive
                draining = False
                progressing = False
                for marker in root.glob(key + '-*.active.json'):
                    doc = read_json(marker)
                    owner = doc.get('owner')
                    if not owner or not alive(owner):
                        if not blocked.exists():
                            _block(root, key, endpoint, role,
                                   RuntimeError('Interrupted request owner; retained marker: ' + str(marker)))
                        break
                    draining |= doc.get('phase') == 'cancelled_waiting_drain'
                    progressing |= time.time() - doc.get('generation_progress_at', 0) < 10
                if blocked.exists():
                    raise EndpointQuarantined('Endpoint is quarantined; inspect ' + str(blocked))
                if not draining:
                    for index in range(cfg[role + '_inflight']):
                        candidate = (root / (key + f'-{index}.lock')).open('a')
                        try:
                            fcntl.flock(candidate, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        except BlockingIOError:
                            candidate.close()
                            continue
                        handle = candidate
                        active = root / (key + f'-{index}.active.json')
                        if active.exists():
                            _block(root, key, endpoint, role,
                                   RuntimeError('Interrupted request owner; retained marker: ' + str(active)))
                            raise EndpointQuarantined('Endpoint is quarantined; inspect ' + str(blocked))
                        token = uuid.uuid4().hex
                        write_json(active, {'endpoint': endpoint, 'role': role, 'owner': identity(os.getpid()),
                                            'thread_id': threading.get_ident(), 'token': token,
                                            'started_at': time.time()})
                        _request_local.slot = {'key': key, 'path': active, 'token': token}
                        claimed = True
                        break
            if not claimed:
                # A progressing in-flight request can legitimately take longer
                # than the queue timeout while a cancellation barrier drains.
                if draining and progressing:
                    deadline = time.monotonic() + cfg['queue_seconds']
                if time.monotonic() >= deadline:
                    raise InfraError(role + ' admission timed out before dispatch')
                time.sleep(.05)
        yield
    finally:
        try:
            if claimed:
                with _metadata(root, key):
                    if not blocked.exists():
                        active.unlink()
        finally:
            if claimed:
                _request_local.slot = None
            if handle is not None:
                handle.close()


def clear_quarantine(endpoint, receipt_path):
    """Archive all uncertainty only after OS-verified replacement of the service."""
    import fcntl
    from controller.service_admission import validate_receipt
    receipt = validate_receipt(receipt_path)
    if endpoint_key(receipt['endpoint']) != endpoint_key(endpoint):
        raise ValueError('Receipt is for a different endpoint')
    root, key = _root(), endpoint_key(endpoint)
    path = root / (key + '.blocked.json')
    with _metadata(root, key), ExitStack() as locks:
        if not path.exists():
            return False
        blocked = read_json(path)
        boot = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
        start = int(receipt['child']['start']) / os.sysconf('SC_CLK_TCK')
        if any(event['boot_id'] == boot and start <= event['boot_seconds']
               for event in blocked['events']):
            raise ValueError('Service must have started after every ambiguous request')
        # A new service alone is insufficient while old clients are still active.
        for lock in root.glob(key + '-*.lock'):
            handle = locks.enter_context(lock.open('a'))
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise ValueError('Drain all endpoint clients before clearing quarantine') from exc
        markers = list(root.glob(key + '-*.active.json'))
        write_json(root / (key + '.cleared-' + uuid.uuid4().hex + '.json'),
                   {'blocked': blocked, 'restart_receipt': receipt,
                    'interrupted_requests': [read_json(p) for p in markers],
                    'cleared_at': time.time()})
        for marker in markers:
            marker.unlink()
        path.unlink()
        return True
