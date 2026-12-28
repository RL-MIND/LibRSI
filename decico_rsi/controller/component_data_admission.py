"""Opt-in BFCL v2: independently commit a native verified, ready data pool.
Weight training and all existing weight gates retain their original behavior.
"""
from pathlib import Path
from common import read_jsonl, file_sha256

def admit(parent, current, cache, record, config):
    from librsi.operators.dynmeanbo import assert_student_only
    assert_student_only(config)
    mode=config['data_admission']
    if mode != {'version':2,'mode':'native_verified_qualified_pool_independent_of_weight_gate'}:
        raise ValueError('Unknown component data admission protocol')
    evidence={'data_accepted':False,'model_accepted':bool(record.get('accepted',False)),
              'data_admission_protocol':'componentwise-data-admission-v2'}
    proposal, info=cache.get('data_candidate'),cache.get('data_info')
    if proposal is None or info is None:
        evidence['data_admission_reason']='no_completed_native_data_proposal'
        return current,evidence
    if not info.get('readiness',{}).get('ready') or not info['readiness'].get('qualified'):
        raise ValueError('Native data proposal not verified ready and qualified')
    path=Path(proposal['data_path'])
    rows=read_jsonl(path)
    from benchmarks.bfcl_tasks import validate_sample
    for row in rows: validate_sample(row)
    if (proposal.get('model')!=parent.get('model') or proposal.get('harness')!=parent.get('harness')
        or proposal.get('data_version')!=parent.get('data_version',0)+1):
        raise ValueError('Data proposal changed protected state or version')
    # Native preparation already independently verifies semantic correctness,
    # applies readiness floors and journals provenance. Never admit a partial pool.
    if len(rows)!=info['pool_size'] or not info.get('source_provenance'):
        raise ValueError('Native verified pool receipt missing or inconsistent')
    result={**current,'data_path':str(path),'data_version':proposal['data_version']}
    evidence.update(data_accepted=True,state_updated=result!=parent,
        data_admission_reason='native_verified_ready_pool_independent_of_weight_gate',
        data_admission_receipt={'path':str(path),'sha256':file_sha256(path),
        'samples':len(rows),'readiness':info['readiness'],'weight_gate_unchanged':True})
    return result,evidence
