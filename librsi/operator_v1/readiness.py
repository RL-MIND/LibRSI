"""Fail-closed activation: preparation artifacts cannot start a formal experiment."""
import json
from pathlib import Path

def require_live_readiness(config):
    if config.get('protocol')!='operator-v1':return
    marker=config.get('operator_v1_readiness_receipt')
    if not marker:raise RuntimeError('operator-v1 is preparation-only: native integration, assets and live verification must be signed off before launch')
    record=json.loads(Path(marker).read_text())
    required=('native_data_binding','hp_pool_and_loss_validation','role_weight_hashes','partitions_frozen',
              'native_resume_verified','gpu_training_smoke','accounting_transport_hooks','formal_decoding_frozen')
    if record.get('launch_authorized') is not True or any(record.get(k) is not True for k in required):
        raise RuntimeError('Incomplete operator-v1 activation receipt')
