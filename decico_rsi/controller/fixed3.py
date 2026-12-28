"""Fixed-3 opt-in contract; legacy fixed-1 profiles retain their semantics."""


def enabled(config):
    return config.get('fixed3', {}).get('version') == 1


def validate(config):
    if 'fixed3' not in config:
        return
    cfg = config['fixed3']
    if not isinstance(cfg, dict) or type(cfg.get('version')) is not int or cfg['version'] != 1:
        raise ValueError('fixed3.version must be 1')
    if config.get('fixed1', {}).get('decision_tree_version') != 2:
        raise ValueError('Fixed-3 requires protocol 4 decision tree 2')
    if config.get('operator_assistance', {}).get('protocol_version') != 4:
        raise ValueError('Fixed-3 requires protocol 4')
    if cfg.get('candidate_policy') != 'single_domain_evidence_v1':
        raise ValueError('Fixed-3 requires scoped proposal evidence')
    scoped = config.get('harness_search', {}).get('version') != 1
    if cfg.get('scoped_local_gain') is not scoped or cfg.get('policy_review_format_repairs') != 1:
        raise ValueError('Fixed-3 requires scoped gain and one bounded review format repair')
    reward = cfg.get('inner_reward')
    if not isinstance(reward, dict) or set(reward) != {'version','local_success_reward','formal_gain_weight'}:
        raise ValueError('Fixed-3 inner_reward contract is required')
    import math
    if type(reward['version']) is not int or reward['version'] != 1:
        raise ValueError('Unsupported inner reward version')
    for key in ('local_success_reward', 'formal_gain_weight'):
        value = reward[key]
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError('Positive finite inner reward weight required: ' + key)
    for key in ('novelty_feedback', 'refresh_generation_entities'):
        if config.get('data_training', {}).get(key) is not True:
            raise ValueError('Fixed-3 requires data_training.' + key)

