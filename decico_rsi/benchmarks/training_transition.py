"""Explicit pool-bound coverage exception and Data-to-Model transition."""
from pathlib import Path

from common import digest, file_sha256, read_json, write_json
from infra import InspectionRequired

VERSION = 'bfcl-validation-coverage-exception-v1'
DEFICITS = ('multi_turn_miss_func/validation', 'multi_turn_miss_param/validation')


def load(pool_path):
    root = Path(pool_path).parent
    path = root / 'training-transition.json'
    if not path.exists():
        return None
    spec = read_json(path)
    progress = read_json(root / 'progress.json')
    if (spec.get('version') != VERSION or spec.get('preparation_signature') != progress['signature']
            or spec.get('waived_deficits') != list(DEFICITS)
            or spec.get('next_operator') != 'model'
            or spec.get('stop_when_other_floors_met') is not True):
        raise InspectionRequired('Invalid pool-bound training transition')
    return {**spec, 'receipt_path': str(path), 'receipt_sha256': file_sha256(path)}


def apply(status, amendment):
    if amendment is None:
        return status
    path = Path(amendment['receipt_path'])
    if file_sha256(path) != amendment['receipt_sha256'] or load(path.with_name('pool.jsonl')) != amendment:
        raise InspectionRequired('Training transition evidence changed')
    waived = {k: v for k, v in status['deficits'].items() if k in DEFICITS and v}
    blocking = {k: v for k, v in status['deficits'].items() if k not in DEFICITS and v}
    return {**status, 'training_ready': bool(status['qualified'] and not blocking),
            'coverage_exception': amendment, 'waived_deficits': waived, 'blocking_deficits': blocking}


def ready(status):
    return status.get('training_ready', status['ready'])


def adopt_pool(state, run_root, iteration):
    """Keep the model verdict; independently admit explicitly authorized data."""
    root = Path(run_root) / 'data-preparation' / f'{iteration:03d}'
    pool = root / 'pool.jsonl'
    amendment = load(pool)
    if amendment is None:
        return state, None
    summary = read_json(root / 'summary.json')
    status = apply(summary['readiness'], amendment)
    if not ready(status):
        raise InspectionRequired('Authorized transition still has blocking data deficits')
    nested = read_json(root / 'nested-summary.json')
    if nested['status'] != 'candidate_ready' or nested['pool_sha256'] != file_sha256(pool):
        raise InspectionRequired('Prepared training pool changed')
    candidate = {**state, 'data_path': str(pool)}
    if state.get('data_path') != str(pool):
        candidate['data_version'] = state.get('data_version', 0) + 1
    receipt = {'amendment': amendment, 'pool_sha256': file_sha256(pool),
               'state_before': digest(state), 'state_after': digest(candidate),
               'model_unchanged': candidate['model'] == state['model'], 'next_operator': 'model'}
    write_json(root / 'training-pool-admission.json', receipt)
    return candidate, receipt
