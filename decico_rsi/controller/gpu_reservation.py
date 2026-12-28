"""Optional explicit receipts for live memory guards; never ignore model users."""
import hashlib
import json
import os
from pathlib import Path


def verify_guard(entry):
    """Pin UID, start time, exact script/ordinal, script bytes and physical UUID."""
    from controller.seed_service import identity, alive
    process = entry['process']
    if process.get('uid') != os.getuid() or not alive(process) or identity(process['pid']) != process:
        raise ValueError('GPU reservation process is stale or owned by another user')
    script = Path(entry['script'])
    if not script.is_absolute() or script.name != 'gpu_guard.py':
        raise ValueError('GPU reservation must identify its guard script')
    if hashlib.sha256(script.read_bytes()).hexdigest() != entry['script_sha256']:
        raise ValueError('GPU reservation guard code changed')
    args = (Path('/proc')/str(process['pid'])/'cmdline').read_bytes().rstrip(b'\0').split(b'\0')
    wanted = str(script).encode()
    if args.count(wanted) != 1 or args[-2:] != [wanted,str(entry['gpu']).encode()]:
        raise ValueError('GPU reservation command differs from the receipt')
    if type(entry['gpu']) is not int or entry['gpu'] < 0 or not entry['uuid'].startswith('GPU-'):
        raise ValueError('Invalid reservation GPU identity')


def verified_guards(gpu_rows, receipt_path=None):
    """Return only named guards; every other compute PID stays busy."""
    raw = receipt_path or os.environ.get('DECICO_RSI_GPU_RESERVATION_RECEIPT')
    if not raw:
        return set()
    from project_paths import output_path
    receipt = json.loads(output_path(raw, label='GPU reservation receipt').read_text())
    if receipt.get('version') != 1 or not isinstance(receipt.get('guards'), list) or not receipt['guards']:
        raise ValueError('Invalid GPU reservation receipt')
    result = set()
    devices = set()
    for item in receipt['guards']:
        verify_guard(item)
        if not any(r['index']==item['gpu'] and r['uuid']==item['uuid'] for r in gpu_rows):
            raise ValueError('Physical GPU reservation identity changed')
        pair = (item['uuid'],item['process']['pid'])
        if pair in result or item['gpu'] in devices:
            raise ValueError('Duplicate GPU reservation')
        result.add(pair);devices.add(item['gpu'])
    return result
