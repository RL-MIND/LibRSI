"""Imported by vLLM's worker-extension loader, before constructing GPU Worker."""
import json
import os
from pathlib import Path
import socket
import threading
import time

from common import read_json, write_json
from controller.seed_service import identity
from modeling.architecture import validate_weights
from modeling.gdn_adapter import environment_versions, patch_class, EXPECTED_CLASS_HASH
from project_paths import output_path

_state = None
_guard = threading.RLock()


def install():
    global _state
    if _state is not None: return _state
    # Opt-in diagnostics for a stalled decoder. SIGUSR1 only dumps the worker's
    # main Python stack; it does not interrupt requests or change model state.
    if os.environ.get('LIBRSI_WORKER_STACK_DIAGNOSTICS') == '1':
        import faulthandler
        import signal
        faulthandler.register(signal.SIGUSR1, all_threads=False)
    target = output_path(os.environ['RSI_GDN_RECEIPT_DIR'])
    target.mkdir(parents=True, exist_ok=True)
    receipt = target / ('worker-' + str(os.getpid()) + '.json')
    _state = {'schema_version': 1, 'host': socket.gethostname(), 'worker': identity(os.getpid()),
        'api_owner': json.loads(os.environ['RSI_GDN_API_OWNER']),
        'service_endpoint': os.environ['RSI_GDN_SERVICE_ENDPOINT'],
        'requested_backend': os.environ['RSI_GDN_PREFILL_BACKEND'],
        'model': os.environ['RSI_GDN_MODEL_NAME'], 'model_path': os.environ['RSI_GDN_MODEL_PATH'],
        'constructed': 0, 'forward_succeeded': 0, 'status': 'installing', 'created_at': time.time()}
    def observe(stage, selected):
        with _guard:
            _state[stage] += 1
            _state.update(selected_backend=selected, status=stage, updated_at=time.time())
            write_json(receipt, _state)
            if stage == 'forward_succeeded' and _state[stage] == 1:
                print('RSI_GDN_DISPATCH ' + json.dumps({'worker_pid': os.getpid(),
                    'model': _state['model'], 'selected_backend': selected,
                    'status': 'forward_succeeded'}), flush=True)
    try:
        _state['versions'] = environment_versions()
        _state['architecture'] = validate_weights(_state['model_path'], _state['model'])
        if _state['requested_backend'] not in ('fla', 'original'):
            raise ValueError('Invalid requested backend')
        if _state['architecture']['gdn']:
            from vllm.model_executor.models.qwen3_next import ChunkGatedDeltaRule
            patch_class(ChunkGatedDeltaRule, _state['requested_backend'], observe)
            _state.update(status='installed', class_sha256=EXPECTED_CLASS_HASH)
        else:
            _state.update(status='not_applicable', selected_backend='not_applicable')
        write_json(receipt, _state)
        print('RSI_GDN_WORKER ' + json.dumps(_state, sort_keys=True), flush=True)
    except Exception as exc:
        _state.update(status='failed', error_type=type(exc).__name__, error=str(exc))
        write_json(receipt, _state)
        raise
    return _state


class WorkerExtension:
    """The official extension import runs install in every inference worker."""
    def rsi_gdn_status(self):
        return dict(_state)


install()
