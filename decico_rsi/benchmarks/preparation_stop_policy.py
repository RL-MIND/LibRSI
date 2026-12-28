"""Explicit, per-preparation-bound readiness stopping amendment."""
from pathlib import Path
from common import read_json, write_json, file_sha256
from infra import InspectionRequired

POLICY = 'bfcl-data-readiness-stop-v1'

def load(run_root, output):
    root, output = Path(run_root), Path(output)
    amendment = root/'data-readiness-stop-amendment.json'
    if not amendment.exists():
        if (output/'preparation-stop-policy.json').exists():
            raise InspectionRequired('Preparation stopping amendment disappeared')
        return None
    spec = read_json(amendment)
    if (spec.get('policy') != POLICY or type(spec.get('effective_from_iteration')) is not int
            or spec['effective_from_iteration'] < 1 or spec.get('minimum_new_verified_train_samples') != 8
            or spec.get('stop_condition') != 'full_readiness_after_durable_commit'):
        raise InspectionRequired('Invalid preparation stopping amendment')
    if output.parent.resolve() != (root/'data-preparation').resolve() or not output.name.isdigit():
        raise InspectionRequired('Stopping policy requires a bound iteration directory')
    resume = spec.get('ready_resume')
    if int(output.name) < spec['effective_from_iteration'] or (
            resume is not None and int(output.name) != spec['effective_from_iteration']):
        if (output/'preparation-stop-policy.json').exists():
            raise InspectionRequired('Cannot deactivate a bound preparation stopping policy')
        return None
    binding = dict(policy=POLICY, iteration=int(output.name), amendment_sha256=file_sha256(amendment),
                   stop_condition=spec['stop_condition'], minimum_new_verified_train_samples=8)
    if resume is not None:
        progress = read_json(output/'progress.json')
        readiness = read_json(output/'readiness.json')
        if (resume != {'preparation_signature': progress['signature'],
                       'pool_sha256': file_sha256(output/'pool.jsonl')}
                or readiness.get('ready') is not True):
            raise InspectionRequired('Ready preparation no longer matches the authorized resume')
    receipt = output/'preparation-stop-policy.json'
    if receipt.exists():
        if read_json(receipt) != binding:
            raise InspectionRequired('Preparation stopping policy changed during preparation')
    elif (output/'progress.json').exists() and resume is None:
        raise InspectionRequired('Cannot apply new stopping policy to an existing preparation')
    else:
        write_json(receipt, binding)
    return binding
