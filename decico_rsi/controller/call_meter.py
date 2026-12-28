"""Durable call accounting for real Student/Teacher completions in a V2 session.

This observer is process scoped so worker-thread episode calls are included.
V2's service lease serializes sessions in a process/server resource namespace.
Simulator calls made by external libraries are reported separately by runners.
Only proposal counts are bounded here; token usage is observational.
"""
import contextlib
import threading
import time
from pathlib import Path

from common import digest, read_json, write_json
from controller.nested_search import BudgetExhausted, NestedIntegrityError

_active = None


class CallMeter:
    def __init__(self, path, limits):
        from token_policy import without_token_limits
        self.path, self.limits = Path(path), without_token_limits(limits)
        self.lock = threading.RLock()
        self.role = 'prepare'
        self.doc = read_json(self.path) if self.path.exists() else {
            'schema_version': 2, 'limits': self.limits, 'calls': {}}
        if self.doc['limits'] != self.limits:
            raise NestedIntegrityError('V2 call limits changed')

    def totals(self):
        calls = list(self.doc['calls'].values())
        def amount(call, key):
            actual = call.get('usage', {}).get(key)
            return int(actual if actual is not None else (call.get('reserved_' + key) or 0))
        return {'calls': len(calls),
                'proposal_calls': sum(c['role'] not in ('execution', 'transfer') for c in calls),
                'prompt_tokens': sum(amount(c, 'prompt_tokens') for c in calls),
                'completion_tokens': sum(amount(c, 'completion_tokens') for c in calls),
                'unfinished_calls': sum(c['status'] != 'complete' for c in calls),
                'unknown_prompt_usage_calls': sum(c.get('usage', {}).get('prompt_tokens') is None for c in calls),
                'unknown_completion_usage_calls': sum(c.get('usage', {}).get('completion_tokens') is None for c in calls)}

    def reserve(self, payload, backend, prompt_tokens):
        with self.lock:
            total = self.totals()
            proposal = self.role not in ('execution', 'transfer')
            if (self.limits is not None and proposal
                    and total['proposal_calls'] >= self.limits['max_proposal_calls']):
                raise BudgetExhausted()
            ident = str(len(self.doc['calls']))
            self.doc['calls'][ident] = {
                'request_sha256': digest(payload), 'backend': backend, 'model': payload['model'],
                'role': self.role, 'status': 'started', 'started_at': time.time(),
                'reserved_prompt_tokens': prompt_tokens, 'reserved_completion_tokens': None,
                'requested_max_tokens': payload.get('max_tokens'), 'budget_protocol': 'bfcl-role-output-budget-v3',
                'prompt_reservation_available': prompt_tokens is not None}
            write_json(self.path, self.doc)
            return ident

    def finish(self, ident, usage):
        with self.lock:
            self.doc['calls'][ident].update(status='complete', usage=usage, completed_at=time.time())
            write_json(self.path, self.doc)

    def transport_failure(self, ident, exc, attempt, retry, generation_may_have_executed=True):
        with self.lock:
            self.doc['calls'][ident].update(
                status='transport_failed', finished_at=time.time(),
                transport_attempt=attempt, retry_scheduled=retry,
                error_type=type(exc).__name__, error=str(exc)[:500],
                response_received=bool(getattr(exc, 'rsi_transport_trace', {}).get('response_headers_received')),
                trace=getattr(exc, 'rsi_transport_trace', None),
                generation_may_have_executed=generation_may_have_executed)
            write_json(self.path, self.doc)

    def http_rejection(self, ident, status, body):
        with self.lock:
            self.doc['calls'][ident].update(status='http_rejected', finished_at=time.time(),
                http_status=status, response_body=body[:1200], generation_may_have_executed=False)
            write_json(self.path, self.doc)

    @contextlib.contextmanager
    def phase(self, name):
        previous, self.role = self.role, name
        try:
            yield
        finally:
            self.role = previous


@contextlib.contextmanager
def activate(meter):
    global _active
    previous, _active = _active, meter
    try:
        yield
    finally:
        _active = previous


@contextlib.contextmanager
def phase(name):
    if _active is None:
        yield
    else:
        with _active.phase(name):
            yield


def reserve(payload, backend, tokenizer, endpoint, prompt_tokens=None):
    meter = _active
    if meter is None:
        return None
    # Usage is observational. No token reservation or extra tokenizer request.
    return meter, meter.reserve(payload, backend, prompt_tokens)


def semantic_generation_request(payload):
    """Only normalize JSON-object message serialization, never ordinary prose."""
    import copy, json
    from common import digest
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result: raise ValueError('Duplicate JSON key')
            result[key] = value
        return result
    normalized = copy.deepcopy(payload)
    for message in normalized.get('messages', []):
        content = message.get('content')
        if not isinstance(content, str): continue
        try: parsed = json.loads(content, object_pairs_hook=unique)
        except (ValueError, TypeError): continue
        if isinstance(parsed, (dict, list)):
            message['content'] = json.dumps(parsed, sort_keys=True, separators=(',', ':'), ensure_ascii=False)
    return digest(normalized)


def generation_continuation(request_sha, payload=None):
    """Explicitly adjudicated unfinished draft; scoped to its original call meter."""
    if _active is None:
        return []
    path = _active.path.with_name('generation-continuation.json')
    if not path.exists():
        return []
    doc = read_json(path)
    if doc['request_sha256'] != request_sha:
        if payload is None or not doc.get('semantic_request_sha256'):
            return []
        if semantic_generation_request(payload) != doc['semantic_request_sha256']:
            return []
        original = read_json(Path(doc['original_trace']))['request']
        if semantic_generation_request(original) != doc['semantic_request_sha256']:
            raise NestedIntegrityError('Continuation original request differs')
        if doc['original_trace'] not in doc['evidence_sha256']:
            raise NestedIntegrityError('Continuation original request lacks evidence')
    from common import file_sha256
    if doc.get('status') != 'cancel_confirmed' or len(doc['rejected']) != 1:
        raise NestedIntegrityError('Invalid generation continuation authorization')
    for name, sha in doc['evidence_sha256'].items():
        if file_sha256(Path(name)) != sha:
            raise NestedIntegrityError('Generation continuation evidence changed')
    return doc['rejected']


def finish(reservation, usage):
    if reservation is not None:
        meter, ident = reservation
        meter.finish(ident, usage)


def transport_failure(reservation, exc, attempt, retry, generation_may_have_executed=True):
    if reservation is not None:
        meter, ident = reservation
        meter.transport_failure(ident, exc, attempt, retry, generation_may_have_executed)


def http_rejection(reservation, status, body):
    if reservation is not None:
        meter, ident = reservation
        meter.http_rejection(ident, status, body)
