"""Fail closed unless a deliberately closed generation is demonstrably drained."""
from contextlib import ExitStack
import time
import httpx


def idle_values(text):
    values = [float(line.rsplit(' ', 1)[1]) for line in text.splitlines()
              if line.startswith(('vllm:num_requests_running{', 'vllm:num_requests_waiting{'))]
    if len(values) != 2 or values != [0.0, 0.0]:
        return False
    return True


def closed_stream(trace, endpoint):
    """A closed budget stream may expire before its first SSE request ID.

    In that case require the durable transport receipt and matching request
    digest. The caller still has to block new admissions, drain every other
    slot, and observe an idle server three times before accepting cancellation.
    """
    if not trace.get('response_closed'):
        return False
    if trace.get('service_request_id'):
        return True
    if not trace.get('budget_cancellation') or not trace.get('request_sha256'):
        return False
    from common import read_json, digest
    from modeling.http_admission import endpoint_key
    from project_paths import output_path
    try:
        record = read_json(output_path(trace['path']))
        return (record.get('status') == 'budget_cancelled' and record.get('response_closed') is True
                and endpoint_key(record['endpoint']) == endpoint_key(endpoint)
                and record['request_sha256'] == trace['request_sha256'] == digest(record['request']))
    except (OSError, ValueError, KeyError, TypeError):
        return False


def confirm_legacy_global_drain(endpoint, role, trace, timeout=None):
    import fcntl
    from common import read_json, write_json
    from modeling.http_admission import _root, endpoint_key, current, owned_slot, _metadata
    if role not in ('student', 'teacher') or not closed_stream(trace, endpoint):
        raise ValueError('Cancellation requires a known model stream and closed response')
    root, key = _root(), endpoint_key(endpoint)
    # A process can have many concurrent episodes. Use the exact thread-local
    # admission token, never infer the cancelled request from a process ID.
    with _metadata(root, key):
        slot, marker = owned_slot(endpoint)
        marker.update(phase='cancelled_waiting_drain', cancellation_trace=trace)
        write_json(slot['path'], marker)
    if timeout is None:
        timeout = current()['generation_seconds']
    deadline = time.monotonic() + timeout
    with ExitStack() as locks:
        # Concurrent cancellations retain their admission slots, but their HTTP
        # streams are already closed. Serialize drain observers and exclude ALL
        # such slots, avoiding mutual wait between cancelled requests.
        coordinator = locks.enter_context((root / (key + '.drain.lock')).open('a'))
        while True:
            try:
                fcntl.flock(coordinator, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                with _metadata(root, key):
                    if any(time.time() - read_json(p).get('generation_progress_at', 0) < 10
                           for p in root.glob(key + '-*.active.json')):
                        deadline = time.monotonic() + timeout
                if time.monotonic() >= deadline:
                    raise TimeoutError('Could not acquire cancellation drain coordinator')
                time.sleep(.1)
        pending = [root / f'{key}-{i}.lock' for i in range(current()[role + '_inflight'])]
        while pending:
            if time.monotonic() >= deadline: raise TimeoutError('Could not drain other endpoint clients')
            with _metadata(root, key):
                if (root / (key + '.blocked.json')).exists():
                    raise ValueError('Existing quarantine cannot be cleared by cancellation')
                for path in pending[:]:
                    active = path.with_suffix('.active.json')
                    if active.exists() and time.time() - read_json(active).get('generation_progress_at', 0) < 10:
                        deadline = time.monotonic() + timeout
                    if active.exists() and read_json(active).get('phase') == 'cancelled_waiting_drain':
                        pending.remove(path)
                        continue
                    handle = path.open('a')
                    try: fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError: handle.close(); continue
                    locks.enter_context(handle); pending.remove(path)
            if pending: time.sleep(.1)
        with _metadata(root, key):
            owned_slot(endpoint)
            cancelled = [read_json(p) for p in root.glob(key + '-*.active.json')]
            if any(m.get('phase') != 'cancelled_waiting_drain' or
                   not closed_stream(m.get('cancellation_trace', {}), endpoint) for m in cancelled):
                raise ValueError('Unexpected active markers after drain')
        consecutive = 0
        with httpx.Client(trust_env=False, timeout=5) as client:
            while time.monotonic() < deadline:
                if (root / (key + '.blocked.json')).exists():
                    raise ValueError('Existing quarantine cannot be cleared by cancellation')
                response = client.get(endpoint.split('/v1')[0] + '/metrics')
                response.raise_for_status()
                consecutive = consecutive + 1 if idle_values(response.text) else 0
                if consecutive == 3:
                    proof = {'time': time.time(), 'endpoint': endpoint, 'trace': trace,
                             'consecutive_idle_observations': 3,
                             'all_other_slots_locked': len(cancelled) == 1,
                             'all_non_cancelled_slots_locked': True,
                             'new_admissions_blocked': True,
                             'cancelled_slots': cancelled, 'admission_token': slot['token'],
                             'environment_action_executed': False, 'usage_unknown': True}
                    proof['request_id_available'] = bool(trace.get('service_request_id'))
                    write_json(__import__('pathlib').Path(trace['path']).with_suffix('.cancel-confirmed.json'), proof)
                    return proof
                time.sleep(.2)
        raise TimeoutError('Server did not confirm generation drain')


def confirm_native(endpoint, role, trace, timeout=None):
    """Confirm only this request's native cleanup, without draining live peers."""
    from pathlib import Path
    from urllib.parse import quote
    from common import write_json
    from controller.seed_service import alive
    from modeling.http_admission import owned_slot
    if role != 'student' or not trace.get('response_closed') or not trace.get('service_request_id'):
        raise ValueError('Cancellation requires a known Student stream and closed response')
    slot, marker = owned_slot(endpoint)
    request_id = trace['service_request_id']
    deadline = time.monotonic() + (60 if timeout is None else timeout)
    url = endpoint.split('/v1')[0] + '/rsi/request-status/' + quote(request_id, safe='')
    previous = None
    with httpx.Client(trust_env=False, timeout=5) as client:
        while time.monotonic() < deadline:
            response = client.get(url)
            response.raise_for_status()
            doc = response.json()
            if (doc.get('schema_version') != 1 or doc.get('service_request_id') != request_id
                    or not alive(doc.get('api_owner', {}))):
                raise ValueError('Request terminal evidence has invalid service identity')
            if doc.get('confirmed_terminal') and doc.get('requests'):
                if previous == doc:
                    client.get(endpoint.split('/v1')[0] + '/health').raise_for_status()
                    proof = {'version': 'request-scoped-native-cleanup-v1', 'time': time.time(),
                        'endpoint': endpoint, 'trace': trace, 'request_terminal_evidence': doc,
                        'admission_token': slot['token'], 'usage_unknown': True,
                        'environment_action_executed': False, 'peer_requests_need_not_be_idle': True}
                    write_json(Path(trace['path']).with_suffix('.cancel-confirmed.json'), proof)
                    return proof
                previous = doc
            else:
                previous = None
            time.sleep(.2)
    raise TimeoutError('Native cleanup of the cancelled request was not confirmed')


def confirm(endpoint, role, trace, timeout=None):
    """Preserve legacy drains; opt-in Student protocols use native evidence."""
    from modeling.reliability_protocol import current
    native = current() is not None or trace.get('signal', {}).get('kind') == 'raw_negative_periodic_prefix'
    if role == 'student' and trace.get('service_request_id') and native:
        return confirm_native(endpoint, role, trace, timeout)
    return confirm_legacy_global_drain(endpoint, role, trace, timeout)
