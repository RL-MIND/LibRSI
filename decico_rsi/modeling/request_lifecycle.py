"""Request-scoped terminal evidence from the owned vLLM API process.

The wrapped native generator must finish cleanup before an abort is confirmed.
Other live generations do not have to finish. No answer or task score is changed.
"""
import asyncio
import json
import os
import time

RECORDS = {}


def install(engine_class):
    original = engine_class.generate
    if getattr(original, '_rsi_lifecycle', False):
        return

    async def generate(self, prompt, sampling_params, request_id, **kwargs):
        record = RECORDS[request_id] = {'request_id': request_id,
            'status': 'running', 'started_at': time.time()}
        native = original(self, prompt, sampling_params, request_id, **kwargs)
        finished = False
        try:
            async for output in native:
                finished = bool(output.finished)
                yield output
        finally:
            # Native generate handles cancellation by awaiting engine.abort().
            # aclose also handles a consumer closing while suspended at yield.
            cleanup = asyncio.create_task(native.aclose())
            try:
                await asyncio.shield(cleanup)
            except asyncio.CancelledError:
                await cleanup
                raise
            finally:
                clean = cleanup.done() and not cleanup.cancelled() and cleanup.exception() is None
                absent = request_id not in self.output_processor.external_req_ids
                record.update(status=('finished' if finished else 'aborted')
                    if clean and absent else 'unconfirmed',
                    native_cleanup_complete=clean, absent_from_output_processor=absent,
                    terminal_at=time.time())

    generate._rsi_lifecycle = True
    engine_class.generate = generate


def observation(request_id):
    # vLLM adds a sequence suffix to the ID exposed by its OpenAI SSE stream.
    rows = [dict(row) for key, row in RECORDS.items()
            if key == request_id or key.startswith(request_id + '-')]
    return {'schema_version': 1, 'service_request_id': request_id,
        'api_owner': json.loads(os.environ['RSI_GDN_API_OWNER']),
        'requests': rows, 'confirmed_terminal': bool(rows) and all(
            row['status'] in ('finished', 'aborted') and row['native_cleanup_complete']
            and row['absent_from_output_processor'] for row in rows)}


class RequestLifecycle:
    """Read-only localhost status route; requests are observed, never replayed."""
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        prefix = '/rsi/request-status/'
        if scope['type'] == 'http' and scope.get('method') == 'GET' and scope['path'].startswith(prefix):
            request_id = scope['path'][len(prefix):]
            body = json.dumps(observation(request_id)).encode()
            await send({'type': 'http.response.start', 'status': 200,
                        'headers': [(b'content-type', b'application/json')]})
            await send({'type': 'http.response.body', 'body': body})
            return
        await self.app(scope, receive, send)
