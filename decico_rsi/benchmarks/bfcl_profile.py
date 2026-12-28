"""Explicit BFCL-only extension to the inherited V4/tree-2 controller."""
from benchmarks.bfcl_partition import STATIC_CATEGORIES as CATEGORIES


def validate(config):
    profile = config.get('bfcl_only')
    if profile is None:
        raise ValueError('DeciCo-RSI requires a BFCL profile')
    if (profile.get('version') != 1 or profile.get('profile') != 'decico_bfcl_dual_candidate_v1'
            or profile.get('audit_learning_access') is not False or profile.get('categories') != list(CATEGORIES)):
        raise ValueError('BFCL experiments require the four single-turn categories and isolated Audit')
    from modeling.student import validate as validate_student
    validate_student(config)
    from modeling.teacher import validate as validate_teacher
    validate_teacher(config)
    from modeling.serving_backend import validate as validate_backend
    validate_backend(config)
    if config.get('model_architecture_policy') != 'preserved_models_gdn_v1':
        raise ValueError('This release requires preserved model identities and an explicit GDN backend')
    from benchmarks.bfcl_official import VERSION as STATIC_VERSION
    VERSION = STATIC_VERSION
    if (profile.get('scoring') != VERSION
            or profile.get('training_context_policy') != 'drop_overlong_then_requalify_v2'):
        raise ValueError('BFCL requires pinned single-turn AST scoring and intact training context')
    if (config.get('domains') != ['bfcl'] or config.get('synthesis_domains') != []
            or config.get('improve_tasks') != 0):
        raise ValueError('BFCL-only requires BFCL tasks only')
    if config.get('user_simulator') or config.get('data_assistance', {}).get('enabled'):
        raise ValueError('BFCL-only uses its own bounded solvers, with category-specific execution contracts')
    weights = {'bfcl/' + c: 1 / len(CATEGORIES) for c in CATEGORIES}
    if (config['training']['source_weights'] != weights or config['robust_gate']['source_weights'] != weights
            or 'bfcl_weight' in config['recipe_space']):
        raise ValueError('BFCL category loss weights and evaluation weights are fixed')
    if config['training'].get('sampling') != 'full_coverage_v1' or config['training'].get('max_steps') != 0:
        raise ValueError('v0.2 requires full-coverage training without a step truncation')
    if config['fixed1']['snapshot'] != {'max_samples': None, 'max_estimated_tokens': None, 'selection': 'all_eligible_v1'}:
        raise ValueError('v0.2 requires the complete qualified training pool')
    generation = profile['generation']
    from budgets import ceiling
    for value in (generation.get('max_parents'), generation.get('correction', {}).get('max_parents'),
                  generation.get('correction', {}).get('max_seconds'), config['data_training'].get('max_seconds')):
        ceiling(value)
    replay = generation.get('replay', {})
    if (replay.get('enabled') is not True or (replay.get('max_samples') is not None and (type(replay['max_samples']) is not int
            or replay['max_samples'] < 1)) or replay.get('source') != 'improve_gold_stability_only'):
        raise ValueError('BFCL requires bounded, explicitly labelled improve replay')
    for key in ('tasks_per_parent','minimum_samples_per_category','minimum_groups_per_category'):
        if type(generation.get(key)) is not int or generation[key] < 1:
            raise ValueError('Positive BFCL generation budget required: ' + key)
    if (generation.get('solver_policy') != 'student_first_ts'
            or type(generation.get('max_solver_retries')) is not int
            or generation['max_solver_retries'] != 2 or 'student_attempts' in generation):
        raise ValueError('BFCL requires fixed Student first and at most two TS solver retries')
    q = config['qualification']
    if q['min_domains'] != 1 or (generation['max_parents'] is not None and q['min_tasks'] > generation['max_parents']):
        raise ValueError('Unreachable BFCL qualification')
    if generation['max_parents'] is not None and q['min_samples'] > generation['max_parents'] * generation['tasks_per_parent']:
        raise ValueError('BFCL generation ceiling below qualification')
    if not config.get('iteration_audit') or config.get('rule_revision_mode') != 'frozen':
        raise ValueError('BFCL profile requires independent audit and frozen rules')
    parallel = config['parallel_evaluation']
    allowed = parallel.get('allowed_gpus')
    excluded = parallel.get('excluded_gpus', [])
    primary = parallel.get('primary_gpus', [])
    if (type(parallel.get('enabled')) is not bool or parallel.get('auto_discover') is not False
            or not isinstance(allowed, list) or not allowed
            or any(not isinstance(values, list) or any(type(g) is not int or g < 0 for g in values)
                   or len(values) != len(set(values)) for values in (allowed, excluded, primary))
            or set(allowed) & set(excluded) or set(primary) & set(excluded)):
        raise ValueError('BFCL requires explicit non-conflicting GPU lanes; no automatic GPU discovery')
    from modeling.initialization import mode
    mode(config['training'])
    if config.get('harness_search', {}).get('local_rule') != 'net_gain':
        raise ValueError('BFCL RSI requires net-gain Harness screening')

    search = config.get('harness_search', {})
    if (search.get('version') != 1 or search.get('selection') != 'best_local'
            or search.get('retain_verified_demonstrations') is not True):
        raise ValueError('BFCL RSI requires ranked local search and verified demonstration retention')
    gate = config.get('robust_gate', {})
    if (gate.get('decision_mode') != 'positive_mean' or gate.get('minimum_gain') != 0
            or gate.get('selection_policy') != {'minimum_gain': 0.0}):
        raise ValueError('BFCL RSI selection requires strict positive mean only')
    if generation.get('correction', {}).get('solver_policy') != 'student_first_ts':
        raise ValueError('Original-task correction requires the TS solver portfolio')
