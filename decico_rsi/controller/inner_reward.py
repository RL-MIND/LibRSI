"""Fixed-3 internal utility: verified local progress plus adopted formal gain.

The two measured targets have separate posterior parameters. A local result is
one completed logical action, not one observation per episode/sample. Formal
Data credit remains a single weighted consumed-pool likelihood. Neither target
reads audit, meta-evaluation, sealed-test or held-out transfer outcomes.
"""
import math

from common import digest

CONTRACT_VERSION = 'fixed3-staged-inner-reward-v1'
TARGET = 'local_success_plus_formal_gain_bonus'
DEFAULTS = {'version': 1, 'local_success_reward': .05, 'formal_gain_weight': 2.0}


def settings(config):
    fixed = config.get('fixed3', {})
    if not isinstance(fixed, dict):
        raise ValueError('fixed3 must be an object')
    raw = fixed.get('inner_reward')
    if raw is None:
        return None
    if not isinstance(raw, dict) or set(raw) - set(DEFAULTS):
        raise ValueError('Unknown fixed3.inner_reward settings')
    value = {**DEFAULTS, **raw}
    if type(value['version']) is not int or value['version'] != 1:
        raise ValueError('Supported fixed3.inner_reward.version is 1')
    for key in ('local_success_reward', 'formal_gain_weight'):
        if type(value[key]) not in (int, float) or not math.isfinite(value[key]) or value[key] <= 0:
            raise ValueError('Inner reward scales must be positive finite numbers')
    return value


def selection_target(head, enabled):
    return TARGET if enabled and head != 'outer.operator' else 'realized_formal_gain'


def _positive_integer(value):
    return type(value) is int and value > 0


def _paired_verdict(payload):
    """Rebuild the existing improve-only predicate; do not invent evidence."""
    from controller.nested_search import local_verdict
    evidence, verdict = payload.get('paired_evidence'), payload.get('local_verdict')
    if not isinstance(evidence, dict) or evidence.get('scope') != 'development_improve_only':
        raise ValueError('Positive local reward requires paired improve evidence')
    width, repeats, targets = (evidence.get(key) for key in ('panel_width', 'repeats', 'target_count'))
    if (not _positive_integer(width) or not _positive_integer(repeats)
            or not _positive_integer(targets) or targets >= width):
        raise ValueError('Local reward requires declared target/control/repeat sizes')
    pairs = evidence.get('pairs')
    if not isinstance(pairs, list) or len(pairs) != width * repeats:
        raise ValueError('Local reward requires every declared paired outcome')
    identities = set()
    first_panel = []
    for index, pair in enumerate(pairs):
        if not isinstance(pair, dict):
            raise ValueError('Malformed local paired evidence')
        expected_role = 'target' if index % width < targets else 'control'
        if (pair.get('split_role') != 'improve' or pair.get('panel_role') != expected_role
                or pair.get('repeat') != index // width
                or type(pair.get('baseline_resolved')) is not bool
                or type(pair.get('candidate_resolved')) is not bool
                or not pair.get('domain') or not pair.get('task_id')
                or not pair.get('split_group') or type(pair.get('seed')) is not int):
            raise ValueError('Local paired evidence has missing/foreign-scope outcomes')
        identity = (pair['domain'], pair['task_id'], pair['split_group'])
        if index < width:
            first_panel.append(identity)
        elif identity != first_panel[index % width]:
            raise ValueError('Local repeated panels do not match')
        key = (identity, pair['repeat'])
        if key in identities:
            raise ValueError('Duplicate local paired observation')
        identities.add(key)
    actual = local_verdict([p['baseline_resolved'] for p in pairs],
                           [p['candidate_resolved'] for p in pairs], targets, width, evidence.get('local_rule', 'legacy'))
    if not isinstance(verdict, dict) or verdict.get('local_pass') is not True or not actual['local_pass']:
        raise ValueError('Local reward contradicts paired candidate evaluation')
    for key in ('gains', 'regressions', 'net', 'target_gains', 'target_regressions', 'control_regressions'):
        if key in verdict and verdict[key] != actual[key]:
            raise ValueError('Local reward summary differs from paired evidence')


def local_observation(decision, outcome, measurement):
    """Derive one immutable local likelihood after both receipts have committed.

    Missing/incomplete observations are censored. A positive label without its
    required evidence fails closed rather than silently awarding credit.
    """
    if decision['node'] == 'outer.operator' or outcome is None or measurement is None:
        return None
    payload = measurement['payload']
    family = decision['node'].split('.', 1)[0]
    success = outcome['success']
    if family in ('harness', 'model'):
        if (payload.get('scope') != 'candidate_local_only'
                or payload.get('decision_family') != family + '_assistance'
                or payload.get('success') is not success
                or payload.get('formal_feedback_used') is not False):
            raise ValueError('Local H/M measurement does not match its completed action')
        if success:
            if payload.get('local_evaluation_complete') is not True or payload.get('failure_kind'):
                raise ValueError('Positive local reward requires a legal evaluated candidate')
            _paired_verdict(payload)
            if family == 'model':
                training = payload.get('training') or {}
                health = training.get('health') or {}
                if (health.get('adapter_moved') is not True
                        or not _positive_integer(training.get('train_steps'))
                        or not training.get('training_result_sha256')
                        or any(type(health.get(key)) not in (int, float)
                               or not math.isfinite(health[key]) for key in ('loss_before', 'loss_after'))):
                    raise ValueError('Model local reward requires completed healthy training evidence')
        elif payload.get('local_evaluation_complete') is True:
            if (payload.get('local_verdict') or {}).get('local_pass') is not False:
                raise ValueError('Rejected local evaluation has no negative verdict')
        elif payload.get('failure_kind') not in ('proposal_invalid', 'training_health_rejected', 'needs_data') \
                and payload.get('reason') not in ('proposal_invalid', 'invalid_advice', 'no_supported_recipe', 'needs_data'):
            raise ValueError('Unmeasured local action cannot become a failure reward')
    elif family == 'data':
        if (payload.get('scope') != 'learning_only' or payload.get('complete') is not True
                or payload.get('local_success') is not success
                or payload.get('formal_gain') is not None or payload.get('formal_accepted') is not None):
            raise ValueError('Local Data reward requires complete improve-only verification')
        count, ids, bindings = (payload.get(key) for key in ('new_sample_count', 'new_sample_ids', 'new_sample_bindings'))
        if (type(count) is not int or count < 0 or not isinstance(ids, list)
                or not isinstance(bindings, list) or count != len(ids) or count != len(bindings)
                or len(set(ids)) != count or success != bool(count)
                or [entry.get('sample_id') for entry in bindings] != ids
                or any(not entry.get('sample_sha256') or not entry.get('content_sha256')
                       or 'execution_arm' not in entry for entry in bindings)):
            raise ValueError('Data reward lacks unique execution-bound new verified samples')
        if success and (payload.get('proposal_valid') is False or payload.get('verification_error')):
            raise ValueError('Invalid Data action cannot receive local reward')
    else:
        raise ValueError('Unsupported local reward family')
    from controller.contextual_belief import design_row
    return {'observation_key': [decision['decision_id'], 'local'],
            'head': decision['reward_head'], 'decision_id': decision['decision_id'],
            'design_row': design_row(decision['reward_head'], decision['action'], decision['reward_features']['values']),
            'reward': float(success), 'target': 'verified_local_success',
            'measurement_sha256': digest(measurement), 'outcome_sha256': digest(outcome),
            'statistical_unit': 'one_completed_logical_action',
            'source_scope': 'improve_only', 'derived_from_immutable_receipts': True}


def posterior(head, local_records, formal_records, candidate_rows, cfg, seed=None):
    """Fit two targets separately, then add their scaled utility predictions.

    This explicit independent-parameter working model does not claim that local
    and formal outcomes, or episodes from the same task, are independent data.
    """
    from controller import contextual_belief as contextual
    seeds = (None, None) if seed is None else tuple(int(digest([seed, channel])[:16], 16)
                                                   for channel in ('local', 'formal'))
    local = contextual.posterior(head, local_records, candidate_rows, seeds[0])
    formal = contextual.posterior(head, formal_records, candidate_rows, seeds[1])
    local['prediction_target'] = 'verified_local_success'
    a, b = cfg['local_success_reward'], cfg['formal_gain_weight']
    actions = {action: {
        'predicted_mean': a * local['actions'][action]['predicted_mean'] + b * formal['actions'][action]['predicted_mean'],
        'predicted_variance': a * a * local['actions'][action]['predicted_variance'] + b * b * formal['actions'][action]['predicted_variance'],
        'local_component_mean': a * local['actions'][action]['predicted_mean'],
        'formal_bonus_mean': b * formal['actions'][action]['predicted_mean'],
    } for action in candidate_rows}
    samples = ({action: a * local['samples'][action] + b * formal['samples'][action]
                for action in candidate_rows} if seed is not None else {})
    return {'model': 'two_target_bayesian_linear_regression', 'head': head,
            'feature_schema': contextual.FEATURE_SCHEMA, 'prediction_target': TARGET,
            'actions': actions, 'samples': samples, 'reward_settings': cfg,
            'sample_semantics': 'internal_utility_draw_not_success_probability',
            'local_observation_count': len(local_records), 'formal_observation_count': len(formal_records),
            'completed_local_logical_actions': len(local_records),
            'channels': {'local': local, 'formal_bonus': formal},
            'statistical_units': 'one_local_action_per_local_likelihood; one_action_or_consumed_joint_pool_per_formal_likelihood',
            'independent_observations_claimed': False,
            'attribution': 'additive_predictive_channels_not_causal_action_credit'}
