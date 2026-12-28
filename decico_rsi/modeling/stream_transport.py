"""Progress-bounded SSE transport; model length is bounded by the serving context."""
import asyncio
from contextlib import suppress
import json
import time
import httpx
from modeling.long_repetition import detect, RepetitiveGeneration
from modeling.episode_budget import BudgetExceeded, observe, remaining as budget_remaining


class StreamFailure(httpx.RemoteProtocolError):
    """An incomplete response cannot be judged or automatically resubmitted."""


def periodic_tail(text, window=8192):
    """Conservative signal, never a repaired answer or a quality verdict."""
    if len(text) < 2 * window:
        return False
    tail = text[-window:]
    return any(tail[period:] == tail[:-period] for period in range(1, 129))


async def consume(endpoint, payload, settings, trace, progress=lambda **kw: None,
                  on_generation_progress=lambda: None):
    request = {**payload, 'stream': True, 'stream_options': {'include_usage': True}}
    timeout = httpx.Timeout(settings['read_seconds'], connect=settings['connect_seconds'])
    text, reasoning, tools, usage = [], [], {}, None
    trace.update(content_parts=text, reasoning_parts=reasoning, tool_deltas=tools, stream_events=0)
    finish = None; done = False; started = time.monotonic()
    request_id = None
    checked_chars = 0
    generated_chars = 0
    async with httpx.AsyncClient(base_url=endpoint, timeout=timeout, trust_env=False) as client:
        async with client.stream('POST', '/chat/completions', json=request) as response:
            trace.update(response_headers_received=True, http_status=response.status_code,
                         headers_seconds=time.monotonic()-started)
            progress(force=True)
            if response.status_code != 200:
                body = await response.aread()
                trace['http_error_body']=body.decode(errors='replace')
                return httpx.Response(response.status_code, content=body,
                    request=httpx.Request('POST', endpoint.rstrip('/')+'/chat/completions'))
            async for line in response.aiter_lines():
                trace['last_read_seconds'] = time.monotonic()-started
                if not line or line.startswith(':'): continue
                if not line.startswith('data:'): continue
                data = line[5:].strip()
                if data == '[DONE]':
                    done = True; trace['done_received'] = True; break
                try: chunk = json.loads(data)
                except ValueError as exc: raise StreamFailure('Invalid SSE JSON') from exc
                if not isinstance(chunk, dict):
                    raise StreamFailure('SSE chunk must be an object')
                if chunk.get('error'):
                    trace['server_error']=chunk['error']
                    raise StreamFailure('Service stream error: '+str(chunk['error'])[:500])
                trace['stream_events'] += 1
                trace.setdefault('first_event_seconds', time.monotonic()-started)
                trace['last_event_seconds'] = time.monotonic()-started
                request_id = chunk.get('id', request_id)
                trace['service_request_id'] = request_id
                if chunk.get('usage') is not None:
                    if not isinstance(chunk['usage'], dict):
                        raise StreamFailure('Invalid usage object')
                    usage = chunk['usage']; trace['usage'] = usage
                for choice in chunk.get('choices', []):
                    if choice.get('index', 0) != 0: raise StreamFailure('Unexpected extra completion choice')
                    delta = choice.get('delta') or {}
                    observe(delta)
                    if delta.get('content') or delta.get('reasoning_content') or delta.get('reasoning') or delta.get('tool_calls'):
                        trace.setdefault('first_token_seconds', time.monotonic()-started)
                    # Empty SSE chunks / keepalives are not generation progress.
                    tool_progress = any(item.get('id') or any(
                        (item.get('function') or {}).get(k) for k in ('name', 'arguments'))
                        for item in delta.get('tool_calls') or [])
                    if (delta.get('content') or delta.get('reasoning_content') or delta.get('reasoning')
                            or tool_progress or choice.get('finish_reason') not in (None, finish)):
                        on_generation_progress()
                        trace['last_generation_progress_seconds'] = time.monotonic()-started
                    if delta.get('content') is not None:
                        text.append(delta['content'])
                        generated_chars += len(delta['content'])
                    for key in ('reasoning', 'reasoning_content'):
                        if delta.get(key) is not None: reasoning.append(delta[key])
                    for item in delta.get('tool_calls') or []:
                        index = item.get('index')
                        if type(index) is not int or index < 0: raise StreamFailure('Invalid tool delta index')
                        target = tools.setdefault(index, {'id': '', 'type': 'function',
                            'function': {'name': '', 'arguments': ''}})
                        if item.get('id'): target['id'] += item['id']
                        if item.get('type'): target['type'] = item['type']
                        for key in ('name', 'arguments'):
                            target['function'][key] += (item.get('function') or {}).get(key) or ''
                    if choice.get('finish_reason') is not None:
                        if choice['finish_reason'] not in ('stop', 'length', 'tool_calls', 'content_filter'):
                            raise StreamFailure('Unknown completion finish reason')
                        if finish is not None and finish != choice['finish_reason']:
                            raise StreamFailure('Conflicting completion finish reasons')
                        finish = choice['finish_reason']; trace['finish_reason'] = finish
                if settings.get('allow_long_repetition_cancel') and generated_chars - checked_chars >= 1024:
                    checked_chars = generated_chars
                    signal = detect(''.join(text), tool_calls=bool(tools))
                    if settings.get('raw_negative_repetition_detection') and periodic_tail(''.join(text)):
                        signal = {'kind':'raw_negative_periodic_prefix','verified_chars':16384,'environment_action_executed':False}
                    if signal and finish is None:
                        trace['long_repetition'] = signal
                        progress(force=True)
                        raise RepetitiveGeneration(signal)
                if progress():
                    generated = ''.join(text) + ''.join(reasoning)
                    if periodic_tail(generated):
                        # Repetition is model behaviour, not proof of a broken service.
                        # Keep the stream until its real stop/length finish + DONE;
                        # never turn a partial response into an answer or a verdict.
                        trace.setdefault('periodic_generation', {
                            'first_seen_seconds': time.monotonic()-started,
                            'action': 'record_only_wait_for_server_finish'})
    if not done or finish is None:
        raise StreamFailure('SSE ended without [DONE] and a completion finish reason')
    message = {'role': 'assistant', 'content': ''.join(text) if text else None}
    if reasoning: message['reasoning_content'] = ''.join(reasoning)
    if tools: message['tool_calls'] = [tools[index] for index in sorted(tools)]
    return httpx.Response(200, json={'id': request_id, 'choices': [
        {'index': 0, 'message': message, 'finish_reason': finish}],
        'usage': usage, 'transport': {'stream': True, 'seconds': time.monotonic()-started}},
        request=httpx.Request('POST', endpoint.rstrip('/')+'/chat/completions'))


async def consume_with_progress_deadline(endpoint, payload, settings, trace, progress=lambda **kw: None):
    """Bound waiting for generation progress, not total duration of a live stream.

    The legacy generation_seconds setting now measures first/progress idle time.
    HTTP read/connect bounds still apply. A serving max_model_len bounds continuous
    decoding; no new token cap, retry, payload change, or scoring rule is introduced.
    """
    loop = asyncio.get_running_loop()
    last_progress = loop.time()
    wall_started = loop.time()
    def activity():
        nonlocal last_progress
        last_progress = loop.time()
    wall_started = loop.time()
    trace['deadline_policy'] = 'generation_progress_idle_v2'
    task = asyncio.create_task(consume(endpoint, payload, settings, trace, progress, activity))
    try:
        while True:
            remaining = settings['generation_seconds'] - (loop.time() - last_progress)
            wall = settings.get('generation_wall_seconds')
            if wall is not None:
                wall_remaining = wall - (loop.time() - wall_started)
                if wall_remaining <= 0:
                    signal = {'version': 'student-service-reliability-v2', 'kind': 'generation_wall_limit',
                              'wall_seconds': wall, 'environment_action_executed': False}
                    trace['generation_limit'] = signal
                    raise RepetitiveGeneration(signal)
                remaining = min(remaining, wall_remaining)
            if remaining <= 0:
                raise asyncio.TimeoutError('No generation progress within deadline')
            budget_left = budget_remaining()
            done, _ = await asyncio.wait({task}, timeout=min(remaining, budget_left) if budget_left is not None else remaining)
            if done:
                return await task
    finally:
        if not task.done():
            task.cancel()
            # Wait for Response/AsyncClient cleanup before releasing admission.
            with suppress(asyncio.CancelledError):
                await task


def completion(endpoint, payload, settings):
    from common import digest, write_json
    from project_paths import RUNTIME_ROOT, output_path
    import uuid
    started=time.monotonic()
    path=output_path(RUNTIME_ROOT/'http-streams'/(uuid.uuid4().hex+'.json'))
    trace={'endpoint':endpoint,'request_sha256':digest(payload),'model':payload.get('model'),
           'request':payload, 'started_at':time.time(),'usage':None,'status':'started',
           'response_headers_received':False,'done_received':False}
    trace['wire_request'] = {**payload, 'stream': True, 'stream_options': {'include_usage': True}}
    trace['wire_request_sha256'] = digest(trace['wire_request'])
    last_saved = 0.0
    heartbeat_progress = None
    def progress(force=False):
        nonlocal last_saved, heartbeat_progress
        now = time.monotonic()
        if force or now-last_saved >= 2:
            observed = trace.get('last_generation_progress_seconds')
            if observed is not None and observed != heartbeat_progress:
                from modeling.http_admission import generation_heartbeat
                generation_heartbeat(endpoint)
                heartbeat_progress = observed
            trace['seconds'] = now-started
            write_json(path, trace)
            last_saved = now
            return True
        return False
    progress(force=True)
    try:
        response=asyncio.run(consume_with_progress_deadline(endpoint, payload, settings, trace, progress))
        trace.update(status='complete' if response.status_code==200 else 'http_error',
                     http_status=response.status_code)
        response.extensions['decico_trace'] = {'path': str(path),
            'response_headers_received': trace['response_headers_received'],
            'stream_events': trace.get('stream_events', 0)}
        return response
    except (RepetitiveGeneration, BudgetExceeded) as exc:
        # consume's response/client contexts have closed before this handler.
        trace.update(status='budget_cancelled' if isinstance(exc, BudgetExceeded) else 'repetition_cancelled', response_closed=True,
                     usage_unknown=trace.get('usage') is None)
        exc.rsi_transport_trace = {'path': str(path), 'response_closed': True,
            'budget_cancellation': isinstance(exc, BudgetExceeded),
            'request_sha256': trace['request_sha256'],
            'response_headers_received': trace['response_headers_received'],
            'stream_events': trace.get('stream_events', 0),
            'service_request_id': trace.get('service_request_id'), 'signal': exc.signal}
        raise
    except asyncio.TimeoutError as exc:
        trace.update(status='progress_deadline_exceeded',error=repr(exc),response_closed=True)
        error = httpx.ReadTimeout('Generation progress deadline exceeded; response closed')
        error.rsi_transport_trace = {'path':str(path), 'response_headers_received':trace['response_headers_received'],
                                    'stream_events':trace.get('stream_events',0)}
        raise error from exc
    except BaseException as exc:
        trace.update(status='interrupted',error=repr(exc),response_closed=True)
        exc.rsi_transport_trace = {'path':str(path), 'response_headers_received':trace['response_headers_received'],
                                   'stream_events':trace.get('stream_events',0)}
        raise
    finally:
        trace['seconds']=time.monotonic()-started
        write_json(path,trace)
