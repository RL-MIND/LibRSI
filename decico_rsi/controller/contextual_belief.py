"""Versioned contextual formal-gain regression, separate from local Beta labels.

Gaussian linear posterior with a zero-mean precision-1 prior and fixed .01
observation noise variance. Data pool rewards use one weighted joint design
row, including a separate background-pool block. This is an additive prediction
model, not identified causal source attribution. No unexecuted-action feedback.
"""
import math
import random

from controller.belief_events import FAILURE_TYPES, BFCL_FAILURE_TYPES

CONTRACT_VERSION = 'fixed1-contextual-formal-gain-v2'
FEATURE_SCHEMA = 'observed-state-bfcl-eight-category-multilabel-v4'
PRIOR_PRECISION = 1.0
NOISE_VARIANCE = .01
HEAD_ACTIONS = {
    'outer.operator': ('data', 'harness', 'model'),
    'harness.assistance': ('student_initial', 'student_revision', 'teacher_proposal'),
    'model.assistance': ('student_initial', 'student_revision', 'teacher_recipe'),
    'data.assistance': ('student_retry', 'temporary_harness', 'teacher', 'background_pool'),
}
FIELDS = (
    'student_success_rate', 'control_success_rate',
    'data_train_groups', 'data_validation_groups', 'data_domain_count', 'data_failure_type_count',
    'model_generation', 'harness_generation', 'data_version',
    'outer_iteration', 'attempt_index', 'student_attempts', 'teacher_attempts', 'temporary_harness_attempts',
    'previous_local_gain', 'previous_control_regression_rate', 'previous_training_healthy',
    'remaining_budget_fraction',
)
RATES = {'student_success_rate', 'control_success_rate',
         'previous_control_regression_rate', 'remaining_budget_fraction'}
FAILURES = (*FAILURE_TYPES, 'unknown')
DOMAINS = ('airline', 'retail', 'telecom', 'bfcl', 'mixed', 'unknown')
BACKGROUND_KINDS = ('existing_pool', 'helper_probe', 'teacher_rescue',
                    'unattributed_assistance', 'unrouted_new_data', 'unspecified')
STAGES = ('outer', 'initial', 'after_student', 'after_temporary_harness', 'after_teacher',
          'after_training_health', 'after_behavior', 'after_local_success', 'revision', 'background', 'other')
FEATURE_NAMES = ('intercept',) + tuple('failure:' + name for name in FAILURES) \
    + tuple('failure_present:' + name for name in BFCL_FAILURE_TYPES) \
    + tuple('domain:' + name for name in DOMAINS) + tuple('stage:' + name for name in STAGES) \
    + tuple('background_kind:' + name for name in BACKGROUND_KINDS) \
    + tuple(item for field in FIELDS for item in (field, field + ':missing'))


def head(node):
    if node == 'outer.operator':
        return node
    family = node.split('.', 1)[0]
    value = family + '.assistance'
    if value not in HEAD_ACTIONS:
        raise ValueError('Unknown contextual reward node: ' + str(node))
    return value


def stage(node):
    if node == 'outer.operator':
        return 'outer'
    if node == 'data.background_pool':
        return 'background'
    if '.initial' in node:
        return 'initial'
    if 'after_local_success' in node:
        return 'after_local_success'
    if 'training_health' in node:
        return 'after_training_health'
    if 'behavior_failure' in node:
        return 'after_behavior'
    positions = {name: node.rfind(token) for name, token in (
        ('after_student', 'student'), ('after_temporary_harness', 'temporary_harness'),
        ('after_teacher', 'teacher'))}
    if max(positions.values()) >= 0:
        return max(positions, key=positions.get)
    return 'revision' if 'revision' in node else 'other'


def features(node, primary_failure, context, *, background_kind=None):
    if not isinstance(context, dict):
        raise ValueError('Contextual selection requires context.learning_context object')
    failure = primary_failure if primary_failure in FAILURES else 'unknown'
    domain = context.get('domain') or 'unknown'
    if domain not in DOMAINS:
        raise ValueError('Contextual domain must be a supported domain, mixed, or unknown')
    if background_kind is not None and background_kind not in BACKGROUND_KINDS:
        raise ValueError('Unsupported background contribution kind')
    bfcl_counts = context.get('bfcl_failure_counts', {})
    if (not isinstance(bfcl_counts, dict) or any(k not in BFCL_FAILURE_TYPES or
            type(v) is not int or v <= 0 for k,v in bfcl_counts.items())):
        raise ValueError('Invalid observed BFCL failure counts')
    values = [1.0] + [float(failure == name) for name in FAILURES] \
        + [float(name in bfcl_counts) for name in BFCL_FAILURE_TYPES] \
        + [float(domain == name) for name in DOMAINS] + [float(stage(node) == name) for name in STAGES] \
        + [float(background_kind == name) for name in BACKGROUND_KINDS]
    observed = {}
    for field in FIELDS:
        value = context.get(field)
        if value is None:
            values.extend((0.0, 1.0))
            observed[field] = None
            continue
        if field == 'previous_training_healthy':
            if type(value) is not bool:
                raise ValueError('previous_training_healthy must be boolean or None')
            normalized = float(value)
        else:
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError('Context field must be finite numeric or None: ' + field)
            if field in RATES:
                if not 0 <= value <= 1:
                    raise ValueError('Context rate must be in [0,1]: ' + field)
                normalized = float(value)
            elif field == 'previous_local_gain':
                if not -1 <= value <= 1:
                    raise ValueError('previous_local_gain must be in [-1,1]')
                normalized = float(value)
            else:
                if value < 0:
                    raise ValueError('Context count/generation must be nonnegative: ' + field)
                if field == 'data_domain_count':
                    normalized = min(float(value) / 4, 1.0)
                elif field == 'data_failure_type_count':
                    normalized = min(float(value) / len(FAILURES), 1.0)
                else:
                    normalized = min(math.log1p(value) / math.log(1025), 1.0)
        observed[field] = value
        values.extend((normalized, 0.0))
    return {'schema': FEATURE_SCHEMA, 'names': list(FEATURE_NAMES), 'values': values,
            'observed': observed, 'domain': domain, 'primary_failure': failure, 'stage': stage(node),
            'bfcl_failure_counts': dict(bfcl_counts),
            'background_kind': background_kind,
            'excluded_from_numeric_features': 'opaque state/model/harness hashes and paths'}


def design_row(reward_head, action, feature_values):
    actions = HEAD_ACTIONS[reward_head]
    if action not in actions or len(feature_values) != len(FEATURE_NAMES):
        raise ValueError('Reward action/features do not match the frozen feature schema')
    if any(type(value) not in (int, float) or not math.isfinite(value) for value in feature_values):
        raise ValueError('Reward feature vector must contain finite numeric values')
    row = [0.0] * (len(actions) * len(FEATURE_NAMES))
    start = actions.index(action) * len(FEATURE_NAMES)
    row[start:start + len(FEATURE_NAMES)] = feature_values
    return row


def posterior(reward_head, observations, candidate_rows, seed=None):
    """One posterior per family, with correlated blocks for joint Data rewards."""
    import numpy as np
    width = len(HEAD_ACTIONS[reward_head]) * len(FEATURE_NAMES)
    precision = np.eye(width, dtype=float) * PRIOR_PRECISION
    information = np.zeros(width, dtype=float)
    for observation in observations:
        row = np.asarray(observation['design_row'], dtype=float)
        if row.shape != (width,) or not np.isfinite(row).all():
            raise ValueError('Invalid persisted contextual design row')
        reward = observation['reward']
        precision += np.outer(row, row) / NOISE_VARIANCE
        information += row * reward / NOISE_VARIANCE
    lower = np.linalg.cholesky(precision)
    mean = np.linalg.solve(lower.T, np.linalg.solve(lower, information))
    theta = None
    if seed is not None:
        rng = random.Random(seed)
        z = np.asarray([rng.gauss(0, 1) for _ in range(width)], dtype=float)
        theta = mean + np.linalg.solve(lower.T, z)
    candidates, samples = {}, {}
    for action, values in candidate_rows.items():
        row = np.asarray(values, dtype=float)
        solved = np.linalg.solve(lower, row)
        candidates[action] = {'predicted_mean': float(row @ mean),
                              'predicted_variance': max(0.0, float(solved @ solved)),
                              'observation_noise_variance': NOISE_VARIANCE}
        if theta is not None:
            samples[action] = float(row @ theta)
    return {'model': 'bayesian_linear_regression', 'head': reward_head,
            'feature_schema': FEATURE_SCHEMA, 'effective_observation_count': len(observations),
            'prior_precision': PRIOR_PRECISION, 'noise_variance': NOISE_VARIANCE,
            'prediction_target': 'realized_formal_gain', 'actions': candidates,
            'samples': samples, 'sample_semantics': 'gain_draw_not_success_probability',
            'attribution': 'additive_predictive_joint_likelihood_not_causal_source_effect'}
