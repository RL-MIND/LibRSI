"""New protocol contract. V1-V3 remain reproducible legacy profiles."""
import math


def validate(config):
    cfg = config.get('fixed1', {})
    if not isinstance(cfg, dict):
        raise ValueError('fixed1 must be an object')
    if 'decision_tree_version' in cfg:
        if type(cfg['decision_tree_version']) is not int or cfg['decision_tree_version'] not in (1, 2):
            raise ValueError('Supported fixed1.decision_tree_version values are 1 and 2')
        if cfg.get('posterior_grouping') != 'failure':
            raise ValueError('Decision tree requires failure-grouped independent node Beta posteriors')
    if 'contextual_reward' in cfg:
        if cfg.get('decision_tree_version') != 2 or cfg['contextual_reward'] != {
                'prior_precision': 1.0, 'noise_variance': .01}:
            raise ValueError('Contextual reward prior/noise are frozen at precision=1 and variance=.01')
    if cfg.get('posterior_grouping') not in ('node', 'failure'):
        raise ValueError('fixed1.posterior_grouping must be node or failure')
    snapshot = cfg.get('snapshot', {})
    if snapshot.get('selection') == 'all_eligible_v1':
        if snapshot.get('max_samples') is not None or snapshot.get('max_estimated_tokens') is not None:
            raise ValueError('Full-pool snapshots cannot carry sampling ceilings')
    else:
        for key in ('max_samples', 'max_estimated_tokens'):
            if type(snapshot.get(key)) is not int or snapshot[key] < 1:
                raise ValueError('Positive snapshot budget required: ' + key)
        if snapshot['max_samples'] < config['qualification']['min_samples']:
            raise ValueError('Snapshot budget below qualification floor')
        if snapshot.get('selection') not in (None, 'stratified_v1', 'qualification_then_size_v1'):
            raise ValueError('Unsupported snapshot selection policy')
    for key in ('max_tasks', 'variants_per_task', 'max_attempts_per_variant'):
        value = cfg.get('bfcl_repair', {}).get(key)
        if type(value) is not int or value < 1:
            raise ValueError('Positive BFCL repair budget required: ' + key)
    if cfg['bfcl_repair']['variants_per_task'] > 3 or cfg['bfcl_repair']['max_attempts_per_variant'] > 2:
        raise ValueError('Supported BFCL repair limits are three variants and two attempts')
    if cfg.get('max_recipe_changes') != 2:
        raise ValueError('Protocol 4 permits one or two changed recipe dimensions')
    from modeling.recipe_space import validate_space, normalize
    validate_space(config['recipe_space'])
    normalize({k: config['training'][k] for k in config['recipe_space']}, config['recipe_space'])
    if config.get('operator_balance') or 'operator_max_gap' in config:
        raise ValueError('Protocol 4 has no scheduler quotas')
    limits = config['operator_assistance']['model']
    if limits['max_trainings_per_context'] < limits['max_trainings_per_iteration']:
        raise ValueError('Context training budget must cover a session')
    from controller.fixed3 import validate as validate_fixed3
    validate_fixed3(config)
    from benchmarks.bfcl_profile import validate as validate_bfcl
    validate_bfcl(config)
