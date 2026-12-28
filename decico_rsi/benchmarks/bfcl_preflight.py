"""Pure BFCL offline preflight without model-service calls."""
from pathlib import Path
from common import file_sha256, read_json, write_json


def check(config_path, output):
    from benchmarks.bfcl_profile import validate
    from benchmarks.robust_gate import validate_coverage
    from learning.scope import load_partition
    from benchmarks.scoring import canonical_answer
    from controller.frozen_campaign import verify
    config = read_json(config_path)
    validate(config)
    campaign = Path(config_path).resolve().parent
    verify(campaign)
    parts = load_partition(config)
    robust = config['robust_gate']
    for role in ('selection','audit','sealed_test'):
        minimum = robust['minimum_selection_groups'] if role=='selection' else robust['minimum_final_groups'][role]
        validate_coverage(parts[role],minimum)
    for members in parts.values():
        for row in members:
            from benchmarks.bfcl_multiturn import is_multiturn, VERSION as MULTI_VERSION, replay_trace
            from benchmarks.bfcl_official import VERSION as STATIC_VERSION
            if row.get('bfcl_scoring') != (MULTI_VERSION if is_multiturn(row) else STATIC_VERSION):
                raise ValueError('Partition scoring differs from the BFCL profile; prepare a new campaign')
            if is_multiturn(row):replay_trace(row)
            else:canonical_answer(row)
    report={'status':'bfcl_offline_preflight_passed','config_sha256':file_sha256(config_path),
        'student':config['student'],'teacher':config['teacher'],
        'architecture_policy':config['model_architecture_policy'],
        'partition_counts':{k:len(v) for k,v in parts.items()},'model_calls':0,'training_runs':0,
        'audit_used_for_learning':False,'service_readiness_checked':False,
        'note':'Dataset/config/runtime consistency only; not a live service or model performance test.'}
    write_json(output,report)
    return report
