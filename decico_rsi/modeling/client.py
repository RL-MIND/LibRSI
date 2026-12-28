"""OpenAI-compatible client for the decico_rsi model service, with identity checks.

The agent model and the frozen user-simulator are both served by the local
vLLM instance. Every chat call records its request sha256, the served model id
and token usage so that episodes are auditable end to end.
"""
import json
from contextlib import nullcontext, contextmanager
from contextvars import ContextVar
import os
import re
import threading
import time
import logging
from pathlib import Path

import httpx
from modeling.episode_budget import BudgetExceeded, remaining as budget_remaining

from common import AGENT_API_BASE, BASE_MODEL_NAME, digest

TIMEOUT = httpx.Timeout(600.0, connect=30.0)
_tls = threading.local()
_repetition_task_failure = ContextVar('repetition_task_failure', default=False)


@contextmanager
def repetition_failure_scope():
    token = _repetition_task_failure.set(True)
    try:
        yield
    finally:
        _repetition_task_failure.reset(token)

# A SEPARATE OpenAI-compatible endpoint the data operator may use to WRITE
# generator scripts (the dedicated data-generation sub-agent). Defaults to the
# shared agent endpoint so data works on a single vLLM instance; set
# DECICO_RSI_DATA_API_BASE (e.g. http://localhost:5051/v1) to offload generation
# to a second Qwen3 instance so high-volume generation does not starve the
# loop's agent / user-sim / gate traffic on the main endpoint.
DATA_API_BASE = (os.environ.get('DECICO_RSI_DATA_API_BASE') or 'http://127.0.0.1:5058/v1')
# Served model name to request on the data sub-agent (may be a STRONGER Qwen3
# than the agent base, since the data operator writes code). Defaults to the
# base agent model name so a single shared instance works.
DATA_MODEL = (os.environ.get('DECICO_RSI_DATA_MODEL') or 'Qwen3.8-27B')
DATA_CHAT_TEMPLATE_KWARGS = json.loads(os.environ.get('DECICO_RSI_DATA_CHAT_TEMPLATE_KWARGS', '{}'))
_data_tls = threading.local()
TRANSPORT_ATTEMPTS = 3


def _http():
    from modeling.elastic_gpu_pool import endpoint as routed_endpoint
    selected = routed_endpoint() or AGENT_API_BASE
    if getattr(_tls, 'client', None) is not None and str(_tls.client.base_url).rstrip('/') != selected.rstrip('/'):
        _tls.client.close(); del _tls.client
    if not getattr(_tls, 'client', None):
        _tls.client = httpx.Client(base_url=selected, timeout=TIMEOUT)
    return _tls.client


def _data_http():
    if not getattr(_data_tls, 'client', None):
        _data_tls.client = httpx.Client(base_url=DATA_API_BASE, timeout=TIMEOUT)
    return _data_tls.client


def _discard_connection(backend):
    local = _tls if backend == 'student' else _data_tls
    old = getattr(local, 'client', None)
    if old is not None:
        del local.client
        try:
            old.close()
        except httpx.HTTPError:
            pass


def _completion_request(payload, backend, transport_settings=None):
    # Optional single-GPU deployment holds the lease until the complete stream
    # has drained. The default multi-GPU path remains a no-op.
    try:
        budget_remaining()
    except BudgetExceeded as exc:
        raise EpisodeTerminationError(str(exc), exc.kind, {'budget': exc.signal}) from exc
    from modeling.single_gpu import inference_access
    from modeling.elastic_gpu_pool import request as elastic_request
    with elastic_request(payload, backend), inference_access(backend):
        if transport_settings is None:
            return _completion_request_active(payload, backend)
        return _completion_request_active(payload, backend, transport_settings)


def _completion_request_active(payload, backend, transport_settings=None):
    """Retry only provably unsent requests; preserve and quarantine ambiguity."""
    from controller import call_meter
    from modeling.budget_protocol import capped_payload
    meter = getattr(call_meter, '_active', None)
    payload = capped_payload(payload, getattr(meter, 'role', 'prepare'), backend)
    from modeling.stream_transport import completion
    from modeling.long_repetition import RepetitiveGeneration
    from modeling.http_admission import current, request_slot, quarantine
    from modeling.resource_access import teacher_access
    from infra import InfraError, EndpointQuarantined
    for attempt in range(TRANSPORT_ATTEMPTS):
        http = _http() if backend == 'student' else _data_http()
        endpoint = str(http.base_url)
        # A Teacher lease wait consumes neither a request slot nor a model call.
        with teacher_access() if backend == 'teacher' else nullcontext():
            with request_slot(endpoint, backend):
                # Admission / model-switch waits may exhaust the episode before
                # any HTTP request is sent. No cancellation or quarantine then.
                try:
                    budget_remaining()
                except BudgetExceeded as exc:
                    raise EpisodeTerminationError(str(exc), exc.kind, {'budget': exc.signal}) from exc
                reservation = call_meter.reserve(payload, backend, http, None)
                try:
                    response = completion(endpoint, payload, {**current(),
                        'allow_long_repetition_cancel': True, **(transport_settings or {})})
                    if response.status_code == 429 or response.status_code >= 500:
                        error = httpx.RemoteProtocolError('Model service HTTP ' + str(response.status_code))
                        error.rsi_transport_trace = response.extensions.get('decico_trace')
                        raise error
                    if response.status_code != 200:
                        call_meter.http_rejection(reservation, response.status_code, response.text)
                    return response, reservation
                except BudgetExceeded as exc:
                    from modeling.cancel_confirmation import confirm
                    try:
                        proof = confirm(endpoint, backend, exc.rsi_transport_trace, timeout=60)
                    except Exception as error:
                        call_meter.transport_failure(reservation, error, attempt + 1, False)
                        quarantine(endpoint, backend, error)
                        raise EndpointQuarantined('Budget cancellation drain not confirmed') from error
                    call_meter.transport_failure(reservation, exc, attempt + 1, False)
                    raise EpisodeTerminationError(str(exc), exc.kind,
                        {'budget': exc.signal, 'trace': exc.rsi_transport_trace, 'cancel_confirmation': proof}) from exc
                except RepetitiveGeneration as exc:
                    from modeling.cancel_confirmation import confirm
                    try:
                        proof = confirm(endpoint, backend, exc.rsi_transport_trace)
                    except Exception as confirmation_error:
                        confirmation_error.rsi_transport_trace = exc.rsi_transport_trace
                        call_meter.transport_failure(reservation, confirmation_error, attempt + 1, False)
                        quarantine(endpoint, backend, confirmation_error)
                        raise EndpointQuarantined('Repetition cancelled but drain not confirmed') from confirmation_error
                    call_meter.transport_failure(reservation, exc, attempt + 1, False)
                    if _repetition_task_failure.get():
                        raise ContextTooLongError('Repetitive generation terminated after confirmed drain',
                            {'reason': 'repetition_repair_exhausted', 'trace': exc.rsi_transport_trace,
                             'cancel_confirmation': proof, 'repetition': exc.signal}) from exc
                    exc.cancel_confirmation = proof
                    raise
                except (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout) as exc:
                    trace = getattr(exc, 'rsi_transport_trace', {})
                    if trace.get('response_headers_received') or trace.get('stream_events'):
                        call_meter.transport_failure(reservation, exc, attempt + 1, False)
                        quarantine(endpoint, backend, exc)
                        raise EndpointQuarantined('Connection failed after response started; inspect preserved trace') from exc
                    retry = attempt + 1 < TRANSPORT_ATTEMPTS
                    call_meter.transport_failure(reservation, exc, attempt + 1, retry,
                                                 generation_may_have_executed=False)
                    _discard_connection(backend)
                    if not retry:
                        raise InfraError('Model unavailable before request dispatch: ' + repr(exc)) from exc
                except BaseException as exc:
                    call_meter.transport_failure(reservation, exc, attempt + 1, False)
                    quarantine(endpoint, backend, exc)
                    _discard_connection(backend)
                    if not isinstance(exc, Exception):
                        raise
                    raise EndpointQuarantined(
                        'Ambiguous model response; no automatic resubmission. Inspect trace and endpoint quarantine: '
                        + repr(exc)) from exc
        time.sleep(0.5 * 2 ** attempt)


class ServiceIdentityError(RuntimeError):
    pass


class RequestRejectedError(ServiceIdentityError):
    retryable = False


class EpisodeTerminationError(RequestRejectedError):
    """Observed agent behavior exhausted an episode's bounded recovery.

    Distinct from HTTP rejection, service identity or transport failures.
    The evaluator may score this as a failed task under its sealed policy.
    """
    def __init__(self, message, kind, details=None):
        super().__init__(message)
        self.kind = kind
        self.details = details or {}


class ContextTooLongError(RuntimeError):
    """Prompt exceeded the server's context window; an episode-level failure,
    not an infrastructure failure."""

    def __init__(self, message, details=None):
        super().__init__(message)
        self.details = details or {}


def assert_teacher_served(model):
    if model != DATA_MODEL:
        raise ServiceIdentityError('Teacher identity differs from configured data model')
    from modeling.resource_access import teacher_access
    with teacher_access():
        response = _data_http().get('/models')
    response.raise_for_status()
    ids = [item['id'] for item in response.json()['data']]
    if model not in ids:
        raise ServiceIdentityError(f'teacher {model!r} not served: {ids}')


def verify_serving_profile(requirements):
    """Check precommitted server capacities before any experimental work."""
    if set(requirements) not in ({'student'}, {'student', 'teacher'}):
        raise ValueError('Serving profile must declare student and teacher')
    observed = {}
    for role, http, expected_model in (
            ('student', _http(), BASE_MODEL_NAME),
            ('teacher', _data_http(), DATA_MODEL)):
        if role not in requirements:
            continue
        requirement = requirements[role]
        if set(requirement) != {'model', 'max_model_len'} or requirement['model'] != expected_model:
            raise ServiceIdentityError(f'{role} serving profile model differs from configured client')
        window = requirement['max_model_len']
        if type(window) is not int or window < 1:
            raise ValueError('Serving max_model_len must be a positive integer')
        from modeling.resource_access import teacher_access
        with teacher_access() if role == 'teacher' else nullcontext():
            response = http.get('/models')
        response.raise_for_status()
        entries = [item for item in response.json()['data'] if item['id'] == expected_model]
        if len(entries) != 1 or entries[0].get('max_model_len') != window:
            raise ServiceIdentityError(f'{role} model/capacity differs from sealed serving profile')
        observed[role] = {'model': expected_model, 'max_model_len': window}
    return observed


def served_model_id():
    data = _http().get('/models').json()['data']
    return [m['id'] for m in data]


def assert_base_served():
    ids = served_model_id()
    if BASE_MODEL_NAME not in ids:
        raise ServiceIdentityError(f'base model {BASE_MODEL_NAME} not served: {ids}')


def hot_load_lora(name, path):
    # Adapter buffers are unavailable while vLLM sleeps. Hold the memory
    # lease through registration, including cache-reuse after a restart.
    from modeling.single_gpu import inference_access
    with inference_access('student', exclusive=True):
        return _hot_load_lora_active(name, path)


def _hot_load_lora_active(name, path):
    """Register an immutable candidate, or verify an earlier registration.

    An evaluation retry can reach this point after training and registration
    already succeeded. Never overwrite a registered adapter: its name alone
    is not evidence that the service is using the requested artifact.
    """
    def already_registered():
        response = _http().get('/models')
        response.raise_for_status()
        entries = [entry for entry in response.json()['data'] if entry['id'] == name]
        if not entries:
            return False
        if (len(entries) != 1 or not entries[0].get('root')
                or Path(entries[0]['root']).resolve() != Path(path).resolve()):
            raise ServiceIdentityError(
                f'adapter {name!r} is registered with a different or unverifiable path')
        return True

    if name == BASE_MODEL_NAME:
        raise ServiceIdentityError('Cannot register an adapter under the base model name')
    if already_registered():
        return
    r = _http().post('/load_lora_adapter',
                     json={'lora_name': name, 'lora_path': str(path)})
    if r.status_code not in (200, 201):
        # Another registration can finish between GET and POST. A duplicate
        # response is recoverable only after verifying the actual served path.
        if (r.status_code == 400 and 'already been loaded' in r.text
                and already_registered()):
            return
        raise ServiceIdentityError(
            f'load_lora_adapter failed {r.status_code}: {r.text[:300]}')


def unload_lora(name):
    r = _http().post('/unload_lora_adapter', json={'lora_name': name})
    return r.status_code in (200, 201)


def ensure_served(model, adapter_path=None):
    """Idempotent: make sure the requested model id is served. Reloads a
    candidate adapter after a vLLM restart so runs can resume transparently."""
    ids = served_model_id()
    if model in ids:
        return
    if model == BASE_MODEL_NAME:
        raise ServiceIdentityError(f'base model {BASE_MODEL_NAME} not served: {ids}')
    if not adapter_path:
        raise ServiceIdentityError(
            f'candidate {model!r} not served and no adapter_path to reload: {ids}')
    hot_load_lora(model, adapter_path)
    ids = served_model_id()
    if model not in ids:
        raise ServiceIdentityError(f'adapter {model!r} failed to appear: {ids}')


def chat(messages, model=BASE_MODEL_NAME, tools=None, temperature=0.0,
         max_tokens=None, seed=None, response_format=None, top_p=None, top_k=None):
    """One completion under the frozen BFCL role-specific output budget.

    Explicit smaller caller limits are honored; input is never trimmed.
    Returns (message_dict, usage_dict, request_sha256).
    """
    from modeling.encoding import CHAT_TEMPLATE_KWARGS
    payload = {'model': model, 'messages': messages, 'temperature': temperature,
               'chat_template_kwargs': dict(CHAT_TEMPLATE_KWARGS)}
    if max_tokens is not None:payload['max_tokens'] = max_tokens
    if top_p is not None:
        if not 0 < top_p <= 1:raise ValueError('Invalid top_p')
        payload['top_p'] = top_p
    if top_k is not None:
        if type(top_k) is not int or top_k != -1:raise ValueError('SPIN top_k must disable top-k filtering')
        payload['top_k'] = top_k
    if response_format:payload['response_format']=response_format
    if tools:
        payload['tools'] = tools
        payload['tool_choice'] = 'auto'
    if seed is not None:
        payload['seed'] = seed
    from controller import call_meter
    from modeling.reliability_protocol import prepare_payload, validate_response
    payload = prepare_payload(payload)
    from modeling.budget_protocol import capped_payload
    payload = capped_payload(payload, getattr(getattr(call_meter, '_active', None), 'role', 'prepare'), 'student')
    from controller import call_meter
    from modeling.generation_recovery import (
        MAX_REPAIRS, VERSION, repetition, repair_payload, aggregate_usage)
    from modeling.long_repetition import RepetitiveGeneration
    rejected = call_meter.generation_continuation(digest(payload), payload)
    original = payload
    if rejected:
        payload = repair_payload(original, len(rejected))
    for attempt in range(len(rejected), MAX_REPAIRS + 1):
        try:
            r, reservation = _completion_request(payload, 'student')
        except RepetitiveGeneration as exc:
            rejected.append({'attempt': attempt, 'request_sha256': digest(payload),
                'usage': {}, 'signal': exc.signal, 'version': 'long-generation-recovery-v1',
                'trace': exc.rsi_transport_trace, 'cancel_confirmation': exc.cancel_confirmation,
                'environment_action_executed': False})
            if attempt == MAX_REPAIRS:
                raise ContextTooLongError('long repetition exhausted repairs',
                    {'reason': 'repetition_repair_exhausted', 'recovery_attempts': rejected}) from exc
            payload = repair_payload(original, attempt + 1)
            continue
        request_sha = digest(payload)
        if r.status_code != 200:
            text = r.text[:300]
            if r.status_code == 400 and ('context' in text or 'length' in text):
                raise ContextTooLongError(f'context overflow: {text}',
                    {'phase': 'request', 'reason': 'server_context_rejection',
                     'request_sha256': request_sha, 'recovery_attempts': rejected})
            raise RequestRejectedError(f'chat failed {r.status_code}: {text}')
        body = r.json()
        choice = body['choices'][0]
        usage = {**(body.get('usage') or {}), 'finish_reason': choice.get('finish_reason')}
        call_meter.finish(reservation, usage)
        if choice.get('finish_reason') == 'content_filter':
            raise RequestRejectedError('Service filtered completion; no task verdict')
        # Only fully drained stop completions can use format recovery. Network
        # failures, identity mismatches and length exhaustion keep their policy.
        from modeling.structured_recovery import invalid_draft
        malformed = (invalid_draft(payload, choice.get('message') or {})
                     if choice.get('finish_reason') == 'stop' else None)
        if malformed:
            rejected.append({'attempt': attempt, 'request_sha256': request_sha,
                'draft_sha256': digest(choice.get('message')), 'usage': usage,
                'signal': malformed, 'version': 'structured-output-recovery-v1',
                'trace': r.extensions.get('decico_trace'),
                'environment_action_executed': False})
            if attempt < MAX_REPAIRS:
                payload = repair_payload(original, attempt + 1, structured=True)
                continue
            raise EpisodeTerminationError('Structured output exhausted bounded same-student repairs',
                'invalid_structured_output', {'usage': aggregate_usage(usage, rejected[:-1]),
                    'request_sha256': request_sha, 'recovery_attempts': rejected,
                    'environment_action_executed': False})
        signal = repetition(choice.get('message'))
        if signal and choice.get('finish_reason') in ('stop', 'length') and attempt < MAX_REPAIRS:
            rejected.append({'attempt': attempt, 'request_sha256': request_sha,
                'draft_sha256': digest(choice['message']), 'usage': usage, 'signal': signal,
                'version': VERSION, 'trace': r.extensions.get('decico_trace'),
                'environment_action_executed': False})
            # Fully received drafts are retained in the stream trace and meter.
            # Never append the defective draft or rerun a completed task/grade.
            payload = repair_payload(original, attempt + 1)
            continue
        if rejected:
            usage = aggregate_usage(usage, rejected)
            usage['generation_recovery']['effective_request'] = payload
        if choice.get('finish_reason') == 'length' or signal:
            raise ContextTooLongError('repetitive generation exhausted repairs' if signal else
                'context exhausted: incomplete response',
                {'phase': 'generation', 'reason': 'repetition_repair_exhausted' if signal else 'generation_length',
                 'finish_reason': choice.get('finish_reason'), 'usage': usage,
                 'request_sha256': request_sha, 'partial_response': choice.get('message'),
                 'recovery_attempts': rejected})
        validate_response(payload, choice['message'])
        return choice['message'], usage, request_sha


def data_chat(messages, model=None, tools=None, temperature=0.0,
              max_tokens=None, seed=None, response_format=None):
    """One chat completion against the data-sub-agent endpoint (DATA_API_BASE),
    defaulting the requested model to DATA_MODEL (which may be a stronger Qwen3
    than the agent base, since the data operator writes generation scripts)."""
    if os.environ.get('DECICO_RSI_STUDENT_ONLY') == '1':
        raise ServiceIdentityError('Auxiliary model route forbidden in student_only mode')
    payload = {'model': model or DATA_MODEL, 'messages': messages,
               'temperature': temperature}
    if DATA_CHAT_TEMPLATE_KWARGS:
        payload['chat_template_kwargs'] = DATA_CHAT_TEMPLATE_KWARGS
    if response_format:
        payload['response_format'] = response_format
    if tools:
        payload['tools'] = tools
        payload['tool_choice'] = 'auto'
    if seed is not None:
        payload['seed'] = seed
    request_sha = digest(payload)
    from controller import call_meter
    # Omit max_tokens, including any legacy caller value: the service owns its
    # physical context limit. There is no per-call or cumulative token quota.
    r, reservation = _completion_request(payload, 'teacher')
    if r.status_code != 200:
        text = r.text[:300]
        if r.status_code == 400 and ('context' in text or 'length' in text):
            raise ContextTooLongError(f'context overflow: {text}')
        raise RequestRejectedError(f'data_chat failed {r.status_code}: {text}')
    body = r.json()
    choice = body['choices'][0]
    usage = body.get('usage') or {}
    usage = {**usage, 'finish_reason': choice.get('finish_reason')}
    call_meter.finish(reservation, usage)
    if choice.get('finish_reason') == 'content_filter':
        raise RequestRejectedError('Teacher filtered completion; no task verdict')
    if choice.get('finish_reason') == 'length':
        raise ContextTooLongError('context exhausted: incomplete teacher response')
    return choice['message'], usage, request_sha


class StructuredGenerationError(ValueError):
    def __init__(self, msg, records):
        super().__init__(msg)
        self.records = records


def structured(system, payload, required, attempts=3, model=BASE_MODEL_NAME):
    """Force a JSON object with required keys; feed errors back for repair."""
    messages = [{'role': 'system', 'content': system},
                {'role': 'user', 'content': payload}]
    records = []
    for _ in range(attempts):
        try:
            message, usage, sha = chat(messages, model=model, temperature=0.0)
        except Exception as exc:
            from modeling.generation_failure import terminal
            failure = terminal(exc)
            if failure is None or failure['kind'] == 'server_context_rejection':raise
            raise StructuredGenerationError('Bounded structured generation failed',
                records + [{'generation_failure': failure}]) from exc
        text = message.get('content') or ''
        records.append({'request_sha256': sha, 'text': text[:4000], 'usage': usage})
        candidate = text.strip()
        if candidate.startswith('```'):
            candidate = re.sub(r'^```[a-zA-Z]*\n|\n?```$', '', candidate).strip()
        start, end = candidate.find('{'), candidate.rfind('}')
        value = None
        if start != -1 and end > start:
            try:
                value = json.loads(candidate[start:end + 1])
            except (ValueError, TypeError):
                value = None
        if isinstance(value, dict) and all(k in value for k in required):
            return value, records
        messages.append({'role': 'assistant', 'content': text})
        messages.append({'role': 'user', 'content':
                         'Your reply was not a JSON object with the required keys: '
                         + ','.join(required) + '. Reply with ONLY the JSON object.'})
    raise StructuredGenerationError('structured generation failed', records)


def configure_teacher(settings):
    """Use the sealed campaign settings, including subprocesses and resumed runs."""
    global DATA_MODEL, DATA_API_BASE, DATA_CHAT_TEMPLATE_KWARGS
    model, api = settings['model'], settings['api_base']
    if not isinstance(model,str) or not model or not isinstance(api,str) or not api.startswith(('http://','https://')):
        raise ValueError('Invalid teacher configuration')
    if getattr(_data_tls,'client',None) is not None:
        _data_tls.client.close()
        del _data_tls.client
    DATA_MODEL, DATA_API_BASE = model, api
    DATA_CHAT_TEMPLATE_KWARGS = settings.get('chat_template_kwargs', {'enable_thinking':False})


def spin_raw_chat(messages, model=BASE_MODEL_NAME, temperature=1.0, seed=None):
    """One raw opponent sample. Confirmed terminal prefixes are valid negatives.

    Never repair/resample an opponent response or execute its tool calls.
    """
    from modeling.encoding import CHAT_TEMPLATE_KWARGS
    from modeling.long_repetition import RepetitiveGeneration
    from common import read_json
    from controller import call_meter
    payload = dict(model=model,messages=messages,temperature=temperature,top_p=1.0,top_k=-1,
                   chat_template_kwargs=dict(CHAT_TEMPLATE_KWARGS))
    if seed is not None:payload['seed']=seed
    try:
        response,reservation=_completion_request(payload,'student',{'raw_negative_repetition_detection':True})
    except RepetitiveGeneration as exc:
        trace=read_json(Path(exc.rsi_transport_trace['path']))
        message={'role':'assistant','content':''.join(trace.get('content_parts',[])) or None,'_rsi_raw_prefix':True}
        if trace.get('tool_deltas'):
            message['tool_calls']=[v for k,v in sorted(trace['tool_deltas'].items(),key=lambda kv:int(kv[0]))]
        usage={'completion_tokens':None,'finish_reason':'confirmed_repetition_prefix',
               'raw_opponent_sample':True,'cancel_confirmation':exc.cancel_confirmation,
               'transport_trace':exc.rsi_transport_trace}
        return message,usage,digest(payload)
    response.raise_for_status()
    body=response.json();choice=body['choices'][0];usage={**(body.get('usage') or {}),'finish_reason':choice['finish_reason'],'raw_opponent_sample':True}
    call_meter.finish(reservation,usage)
    if choice['finish_reason'] not in ('stop','length','tool_calls'):
        raise RequestRejectedError('Unsupported raw opponent termination')
    message=dict(choice['message'])
    if choice['finish_reason']=='length':message['_rsi_raw_prefix']=True
    return message,usage,digest(payload)
