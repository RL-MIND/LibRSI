"""Explicitly start one project-owned auxiliary model service on an idle GPU.

Nothing is launched by importing this module or by run_experiments itself.
The command runs in the foreground; stopping it reaps only its own service.
"""
import argparse
import os
from pathlib import Path
import socket
import sys

from common import write_json
from controller import seed_service
from project_paths import RUNTIME_ROOT, RESOURCE_ROOT, output_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True, help='Existing read-only model weight directory')
    parser.add_argument('--model-name', required=True)
    parser.add_argument('--gpu', type=int, required=True)
    parser.add_argument('--exclude-gpus', type=int, nargs='*', required=True, help='List reserved GPUs explicitly, or pass the flag alone for none')
    parser.add_argument('--port', type=int, required=True)
    parser.add_argument('--max-model-len', type=int, default=32768)
    parser.add_argument('--min-free-mib', type=int, default=76000)
    parser.add_argument('--gpu-memory-utilization', type=float, default=0.90)
    parser.add_argument('--gdn-prefill-backend', choices=['original', 'fla'], default='fla')
    parser.add_argument('--backend-receipt-dir', help='Stable project-local receipt directory across service restarts')
    parser.add_argument('--output', required=True, help='New project-local service directory')
    args = parser.parse_args(argv)
    from librsi.deployment import assert_execution_allowed
    admission=assert_execution_allowed()
    root = output_path(args.output, label='owned model service output')
    receipt_dir = output_path(args.backend_receipt_dir or root/'gdn-workers', label='GDN worker receipts')
    if root.exists():
        raise ValueError('Use a new owned service output directory')
    if not sys.platform.startswith('linux'):
        raise ValueError('Owned model service execution requires Linux')
    from librsi.deployment import assert_gpu_allowed
    assert_gpu_allowed(args.gpu,'inference')
    if args.gpu < 0 or args.gpu in args.exclude_gpus:
        raise ValueError('Requested GPU is invalid or reserved')
    if not 1024 <= args.port <= 65535 or args.max_model_len < 1 or args.min_free_mib < 1:
        raise ValueError('Invalid service port/context/memory budget')
    if not 0 < args.gpu_memory_utilization < 1:
        raise ValueError('GPU memory utilization must be between zero and one')
    model = Path(args.model).expanduser().resolve()
    if not model.is_dir():
        raise ValueError('Model weights must be an existing readable directory')
    from modeling.architecture import validate_weights
    architecture = validate_weights(model, args.model_name)
    settings = {'allowed_gpus': [args.gpu], 'excluded_gpus': args.exclude_gpus,
                'min_free_memory_mb': args.min_free_mib}
    available = seed_service.eligible(seed_service.inventory(), settings)
    if len(available) != 1:
        raise ValueError('Requested GPU is busy, invisible or below the memory budget; no task was stopped')
    gpu = available[0]
    import fcntl
    leases = output_path(RESOURCE_ROOT/'parallel-gpu-leases')
    leases.mkdir(parents=True, exist_ok=True)
    with (leases/f'gpu-{args.gpu}.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError('Requested GPU is already leased') from exc
        current = seed_service.eligible(seed_service.inventory(), settings)
        if not any(row['index'] == gpu['index'] and row['uuid'] == gpu['uuid'] for row in current):
            raise ValueError('GPU became busy or changed physical identity')
        # Check before creating output, and do not stop any existing listener.
        with socket.socket() as probe:
            probe.bind(('127.0.0.1', args.port))
        root.mkdir(parents=True)
        spec = root/'service.json'
        write_json(spec, {'owner': admission['guardian'] if admission is not None else seed_service.identity(os.getpid()), 'gpu': gpu['index'],
            'architecture': architecture,
            'gdn_backend': args.gdn_prefill_backend, 'gdn_receipt_dir': str(receipt_dir),
            'uuid': gpu['uuid'], 'command': seed_service.serving_command(args.port, args.max_model_len,
                model=model, model_name=args.model_name, gdn_backend=args.gdn_prefill_backend,
                gpu_memory_utilization=args.gpu_memory_utilization), 'log': str(root/'service.log'),
            'service': {'endpoint': f'http://127.0.0.1:{args.port}/v1', 'model': args.model_name}})
        print('Ownership receipt (usable after the service starts listening): '+str(spec.with_suffix('.ownership.json')),
              flush=True)
        return seed_service.serve(spec)


if __name__ == '__main__':
    raise SystemExit(main())
