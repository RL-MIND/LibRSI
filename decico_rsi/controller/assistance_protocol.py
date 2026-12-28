"""Versioned assistance contracts and a conservative, durable Teacher ledger."""
import copy
import time
from pathlib import Path

from budgets import ceiling
from common import digest, file_sha256, read_json, write_json
from infra import InfraError


class AssistanceInterrupted(InfraError):
    pass


class AssistanceUnavailable(ValueError):
    pass


class TrainingHealthRejected(RuntimeError):
    def __init__(self, recipe, health):
        self.recipe, self.health = recipe, health
        super().__init__('training_health_rejected: ' + health['failure_code'])


DEFAULTS = {
    'enabled': False, 'protocol_version': 1, 'teacher_backend': 'configured_data_service',
    'harness': {'enabled': True, 'student_candidates': 2, 'teacher_candidates': 1,
                'stop_after_local_pass': True, 'max_teacher_events_per_campaign': 2},
    'model': {'enabled': True, 'trigger_on': ['outer_rejected', 'inner_behavior_rejected',
                                            'training_health_rejected'],
              'retry_timing': 'next_model_iteration', 'max_teacher_events_per_context': 1,
              'max_teacher_events_per_campaign': 2, 'max_trainings_per_iteration': 1,
              'recipe_reference': 'formal_state', 'allow_grid_fallback': False},
    'teacher_calls': {'max_format_repairs': 1},
}

# V2 is an explicit protocol, not a relaxation of the v1 restrictions. The
# finite ceilings are sealed along with the experiment configuration.
V2_DEFAULTS = copy.deepcopy(DEFAULTS)
V2_DEFAULTS.update(
    protocol_version=2, experiment_arm='B', execution_role='production',
    harness_feedback_mode='adaptive_v2', model_recipe_mode='feedback_revision',
    scheduler_rule_evolution='disabled',
    session_budget={'max_proposal_calls': 64, 'max_wall_seconds': 172800,
                    'max_gpu_seconds': 86400, 'max_process_launches': 3})
V2_DEFAULTS['harness'].update(
    diagnostic_batches=1, diagnostic_tasks=4, diagnostic_generation_attempts=2,
    diagnostic_max_tool_calls=128, diagnostic_max_validation_replays=24,
    transfer_target_tasks=2, transfer_control_tasks=2)
V2_DEFAULTS['model'].update(
    max_trainings_per_iteration=2, max_trainings_per_context=2,
    max_train_seconds_per_context=100800, retry_timing='same_context_session',
    revision_route='student_then_conditional_teacher',
    transfer_target_tasks=2, transfer_control_tasks=2,
    trigger_on=['inner_behavior_rejected', 'training_health_rejected'])

# V3 changes who proposes, not the training/gate acceptance predicates.
# Generated Harness diagnostic tasks and competing-hypothesis panels are removed.
V3_DEFAULTS = copy.deepcopy(V2_DEFAULTS)
V3_DEFAULTS.update(protocol_version=3, experiment_arm='bayes_full',
                   harness_feedback_mode='adaptive_v3')
V3_DEFAULTS['harness'] = {k: v for k, v in V3_DEFAULTS['harness'].items()
                        if not k.startswith('diagnostic_')}
V3_DEFAULTS['model']['revision_route'] = 'selected_source_only'


V4_DEFAULTS = copy.deepcopy(V3_DEFAULTS)
V4_DEFAULTS.update(protocol_version=4, experiment_arm='fixed1_full')
V4_DEFAULTS['model'].update(max_trainings_per_context=4, max_teacher_events_per_context=2,
                          max_train_seconds_per_context=201600)
V4_DEFAULTS['session_budget'].update(max_gpu_seconds=201600, max_process_launches=4)


def is_v4(config):
    cfg = settings(config)
    return cfg['enabled'] and cfg['protocol_version'] == 4


def uses_bayesian_routing(config):
    cfg = settings(config)
    return cfg['enabled'] and cfg['protocol_version'] in (3, 4)


def settings(config):
    from token_policy import without_token_limits
    raw = without_token_limits(config.get('operator_assistance', {}))
    if not isinstance(raw, dict):
        raise ValueError('Unknown operator_assistance configuration')
    version = raw.get('protocol_version', 1)
    if type(version) is not int or version not in (1, 2, 3, 4):
        raise ValueError('Only assistance protocol_version=1, 2, 3 or 4 is supported')
    defaults = {1: DEFAULTS, 2: V2_DEFAULTS, 3: V3_DEFAULTS, 4: V4_DEFAULTS}[version]
    if set(raw) - set(defaults):
        raise ValueError('Unknown operator_assistance configuration')
    result = copy.deepcopy(defaults)
    for k, v in raw.items():
        if isinstance(result[k], dict):
            if not isinstance(v, dict) or set(v) - set(result[k]):
                raise ValueError('Unknown assistance settings: ' + k)
            result[k].update(v)
        else:
            result[k] = v
    return result


def is_v2(config):
    cfg = settings(config)
    return cfg['enabled'] and cfg['protocol_version'] == 2


def is_v3(config):
    cfg = settings(config)
    return cfg['enabled'] and cfg['protocol_version'] == 3


def use_session_engine(config):
    """Shared bounded sessions, without treating V3 as a V2 experiment arm."""
    cfg = settings(config)
    return cfg['enabled'] and cfg['protocol_version'] in (2, 3, 4)


def scheduler_only(config):
    return is_v2(config) and settings(config)['scheduler_rule_evolution'] == 'same_start_scheduler_only'


def _positive(section, keys):
    if any((type(section[k]) is not int or section[k] < 1)
           and not (section[k] is None and k in ('max_teacher_events_per_campaign', 'max_seconds', 'max_episodes'))
           for k in keys):
        raise ValueError('Assistance budgets must be positive integers')


def _validate_v2(config, cfg, recursive):
    arm, role = cfg['experiment_arm'], cfg['execution_role']
    if arm not in ('A', 'B', 'C') or role not in ('production', 'rule_trial', 'production_final'):
        raise ValueError('Invalid V2 experiment arm or execution role')
    expected = ('frozen_initial_view', 'precommitted_two_recipes') if arm == 'A' else ('adaptive_v2', 'feedback_revision')
    if (cfg['harness_feedback_mode'], cfg['model_recipe_mode']) != expected:
        raise ValueError('V2 feedback/recipe mode contradicts experiment arm')
    evolution = 'same_start_scheduler_only' if arm == 'C' else 'disabled'
    if cfg['scheduler_rule_evolution'] != evolution:
        raise ValueError('V2 scheduler evolution contradicts experiment arm')
    revision = config.get('rule_revision_mode')
    if arm in ('A', 'B'):
        if recursive or role != 'production' or revision != 'frozen' or config.get('rule_propose_at_end'):
            raise ValueError('V2 A/B require frozen production rules')
    elif role == 'production':
        if revision != 'propose_only' or config.get('rule_propose_at_end') is not True:
            raise ValueError('V2 C production requires scheduler-only propose_only boundaries')
    elif recursive or revision != 'frozen' or config.get('rule_propose_at_end'):
        raise ValueError('V2 trial/final production rules must remain frozen')
    if not config.get('nested_rsi', {}).get('enabled'):
        raise ValueError('Assistance requires nested_rsi.enabled')
    if config.get('gate_confirmation_scope', 'full') != 'full':
        raise ValueError('Assistance requires full outer confirmation')
    if cfg['teacher_backend'] != 'configured_data_service':
        raise ValueError('Teacher must use configured_data_service')
    h, m, calls = cfg['harness'], cfg['model'], cfg['teacher_calls']
    if (h['student_candidates'], h['teacher_candidates']) != (2, 1) or h['stop_after_local_pass'] is not True:
        raise ValueError('Harness V2 requires two Student and one Teacher slots with early stop')
    if h['diagnostic_batches'] != 1 or type(h['diagnostic_batches']) is not int:
        raise ValueError('Harness V2 permits exactly one conditional diagnostic batch')
    if h['diagnostic_generation_attempts'] != 2 or type(h['diagnostic_generation_attempts']) is not int:
        raise ValueError('Harness V2 seals two diagnostic generation attempts')
    if (m['max_trainings_per_iteration'], m['max_trainings_per_context'], m['max_teacher_events_per_context']) != (2, 2, 1):
        raise ValueError('Model V2 requires two trainings and one Teacher event per context')
    if (m['retry_timing'], m['revision_route'], m['recipe_reference'], m['allow_grid_fallback']) != (
            'same_context_session', 'student_then_conditional_teacher', 'formal_state', False):
        raise ValueError('Unsupported V2 Model recipe route/reference')
    if m['allow_grid_fallback'] is not False:
        raise ValueError('V2 cannot enable grid fallback')
    if m['trigger_on'] != ['inner_behavior_rejected', 'training_health_rejected']:
        raise ValueError('V2 cannot use outer feedback to reopen a Model session')
    _positive(h, [k for k in h if k not in ('enabled', 'stop_after_local_pass')])
    _positive(m, ('max_trainings_per_iteration', 'max_trainings_per_context',
                  'max_teacher_events_per_context', 'max_teacher_events_per_campaign',
                  'max_train_seconds_per_context', 'transfer_target_tasks', 'transfer_control_tasks'))
    _positive(cfg['session_budget'], cfg['session_budget'])
    if type(calls['max_format_repairs']) is not int or calls['max_format_repairs'] not in (0, 1):
        raise ValueError('At most one Teacher format repair is supported')
    nested = config['nested_rsi']
    for operator, candidates in (('harness', 3), ('model', 2)):
        opts = nested.get(operator, {})
        if opts.get('max_candidates') != candidates or type(opts.get('max_candidates')) is not int:
            raise ValueError('V2 ' + operator + ' candidate ceiling differs from protocol')
        for key in ('max_episodes', 'max_seconds'):
            if type(opts.get(key)) is not int or opts[key] < 1:
                raise ValueError('V2 requires explicit positive nested ' + operator + '.' + key)


def enabled(config, operator=None):
    cfg = settings(config)
    return cfg['enabled'] and (operator is None or cfg[operator]['enabled'])


def _validate_v3(config, cfg, recursive):
    from controller.decision_router import settings as bayesian_settings
    bayesian_settings(config)
    if (recursive or config.get('rule_revision_mode') != 'frozen' or
            config.get('rule_propose_at_end') or cfg['scheduler_rule_evolution'] != 'disabled'):
        raise ValueError('V3 requires frozen rules; no online meta-scheduler evolution')
    if cfg['execution_role'] != 'production' or not isinstance(cfg['experiment_arm'], str):
        raise ValueError('V3 requires a production experiment identity')
    if (cfg['harness_feedback_mode'], cfg['model_recipe_mode']) != (
            'adaptive_v3', 'feedback_revision'):
        raise ValueError('V3 requires adaptive proposals and feedback recipe revision')
    if cfg['teacher_backend'] != 'configured_data_service':
        raise ValueError('Teacher must use configured_data_service')
    if not config.get('nested_rsi', {}).get('enabled'):
        raise ValueError('V3 requires nested_rsi.enabled')
    if config.get('gate_confirmation_scope', 'full') != 'full':
        raise ValueError('V3 requires full outer confirmation')
    if config.get('cost_weight') != 0:
        raise ValueError('V3 decisions are cost-free: cost_weight must be zero')
    h, m = cfg['harness'], cfg['model']
    if (h['student_candidates'], h['teacher_candidates'], h['stop_after_local_pass']) != (2, 1, True):
        raise ValueError('V3 Harness permits two Student and one Teacher candidates')
    if any(k.startswith('diagnostic_') for k in h):
        raise ValueError('Harness-generated diagnostic tasks were removed in V3')
    if (m['max_trainings_per_iteration'], m['max_trainings_per_context'],
            m['max_teacher_events_per_context']) != (2, 2, 1):
        raise ValueError('V3 Model permits two trainings and one Teacher per context')
    if (m['retry_timing'], m['revision_route'], m['recipe_reference'],
            m['allow_grid_fallback']) != (
            'same_context_session', 'selected_source_only', 'formal_state', False):
        raise ValueError('V3 requires source-locked one-field recipe proposals')
    if m['trigger_on'] != ['inner_behavior_rejected', 'training_health_rejected']:
        raise ValueError('Only first-training health/behavior failures permit revision')
    _positive(h, [k for k in h if k not in ('enabled', 'stop_after_local_pass')])
    _positive(m, ('max_trainings_per_iteration', 'max_trainings_per_context',
                  'max_teacher_events_per_context', 'max_teacher_events_per_campaign',
                  'max_train_seconds_per_context', 'transfer_target_tasks', 'transfer_control_tasks'))
    _positive(cfg['session_budget'], cfg['session_budget'])
    repairs = cfg['teacher_calls']['max_format_repairs']
    if type(repairs) is not int or repairs not in (0, 1):
        raise ValueError('At most one Teacher format repair is supported')
    for operator, candidates in (('harness', 3), ('model', 2)):
        opts = config['nested_rsi'].get(operator, {})
        if type(opts.get('max_candidates')) is not int or opts['max_candidates'] != candidates:
            raise ValueError('V3 candidate ceiling differs from protocol: ' + operator)
        _positive(opts, ('max_episodes', 'max_seconds'))
    data = config.get('data_assistance', {})
    if data.get('enabled') and (data.get('harness_candidates') != 1 or
                                data.get('trigger_attempts') != 1):
        raise ValueError('V3 Data requires one temporary Harness and first-failure routing')


def validate_config(config, recursive=False):
    cfg = settings(config)
    for v in (cfg['enabled'], cfg['harness']['enabled'], cfg['model']['enabled']):
        if type(v) is not bool:
            raise ValueError('Assistance enabled fields must be booleans')
    if not cfg['enabled']:
        return
    if cfg['protocol_version'] == 4:
        from controller.fixed1 import validate
        validate(config)
        compatibility = copy.deepcopy(cfg)
        compatibility['model'].update(max_trainings_per_context=2, max_teacher_events_per_context=1)
        if config.get('harness_search', {}).get('version') == 1:
            if cfg['harness']['stop_after_local_pass'] is not False:
                raise ValueError('BFCL RSI ranks all bounded candidates before choosing')
            compatibility['harness']['stop_after_local_pass'] = True
        return _validate_v3(config, compatibility, recursive)
    if cfg['protocol_version'] == 3:
        return _validate_v3(config, cfg, recursive)
    if cfg['protocol_version'] == 2:
        return _validate_v2(config, cfg, recursive)
    if cfg['protocol_version'] != 1 or type(cfg['protocol_version']) is not int:
        raise ValueError('Only assistance protocol_version=1 is supported')
    if cfg['teacher_backend'] != 'configured_data_service':
        raise ValueError('Teacher must use configured_data_service')
    if recursive or config.get('rule_revision_mode') != 'frozen' or config.get('rule_propose_at_end'):
        raise ValueError('Assistance v1 requires frozen rules; recursive campaigns are unsupported')
    if not config.get('nested_rsi', {}).get('enabled'):
        raise ValueError('Assistance requires nested_rsi.enabled')
    h, m, calls = cfg['harness'], cfg['model'], cfg['teacher_calls']
    if (h['student_candidates'], h['teacher_candidates'], h['stop_after_local_pass']) != (2, 1, True):
        raise ValueError('Harness v1 requires two Student candidates and one Teacher candidate')
    if type(h['stop_after_local_pass']) is not bool:
        raise ValueError('stop_after_local_pass must be boolean')
    if m['retry_timing'] != 'next_model_iteration' or m['recipe_reference'] != 'formal_state':
        raise ValueError('Unsupported Model advice timing/reference')
    if m['allow_grid_fallback'] is not False:
        raise ValueError('Assistance recipes cannot use grid fallback')
    if (m['max_trainings_per_iteration'], m['max_teacher_events_per_context']) != (1, 1):
        raise ValueError('Model v1 requires one training and one Teacher event per context')
    if (not isinstance(m['trigger_on'], list) or not m['trigger_on'] or
            len(set(m['trigger_on'])) != len(m['trigger_on']) or
            set(m['trigger_on']) - set(DEFAULTS['model']['trigger_on'])):
        raise ValueError('Invalid Model advice triggers')
    for section, keys in ((h, ('student_candidates', 'teacher_candidates', 'max_teacher_events_per_campaign')),
                           (m, ('max_trainings_per_iteration', 'max_teacher_events_per_context', 'max_teacher_events_per_campaign'))):
        if any((type(section[k]) is not int or section[k] < 1)
           and not (section[k] is None and k in ('max_teacher_events_per_campaign', 'max_seconds', 'max_episodes'))
           for k in keys):
            raise ValueError('Assistance budgets must be positive integers')
    if type(calls['max_format_repairs']) is not int or calls['max_format_repairs'] not in (0, 1):
        raise ValueError('At most one Teacher format repair is supported')
    nested = config['nested_rsi']
    if h['enabled'] and nested.get('harness', {}).get('max_candidates', 2) != 3:
        raise ValueError('Harness assistance requires max_candidates=3')
    if m['enabled'] and nested.get('model', {}).get('max_candidates', 2) != 1:
        raise ValueError('Model assistance requires max_candidates=1')
    if config.get('gate_confirmation_scope', 'full') != 'full':
        raise ValueError('Assistance requires full outer confirmation')


class TeacherLedger:
    """One writer (the run controller); reserve before dispatch, never reset on crash."""
    def __init__(self, run_root, config):
        self.root = Path(run_root) / 'assistance'
        self.path = self.root / 'budget.json'
        self.cfg = settings(config)

    def available(self, operator, event_id=None):
        """Read-only prefilter; run() still reserves atomically before dispatch."""
        doc = read_json(self.path) if self.path.exists() else {'events': {}}
        if event_id is not None and digest([operator, event_id]) in doc['events']:
            return True  # Existing event is replayed, never charged a second time.
        count = sum(e['operator'] == operator for e in doc['events'].values())
        return count < ceiling(self.cfg[operator]['max_teacher_events_per_campaign'])

    def run(self, operator, event_id, request, compute):
        identity = digest([operator, event_id])
        signature = digest({'request': request, 'policy': self.cfg})
        doc = read_json(self.path) if self.path.exists() else {'schema_version': 1, 'events': {}}
        old = doc['events'].get(identity)
        directory = self.root / 'events' / identity
        result_path = directory / 'result.json'
        if old:
            if old['request_sha256'] != signature:
                raise AssistanceInterrupted('Teacher request changed')
            if old['status'] != 'complete':
                raise AssistanceInterrupted('Unfinished Teacher event; inspect before resuming')
            if not result_path.is_file() or file_sha256(result_path) != old['result_sha256']:
                raise AssistanceInterrupted('Teacher result changed')
            return read_json(result_path)
        count = sum(e['operator'] == operator for e in doc['events'].values())
        if count >= ceiling(self.cfg[operator]['max_teacher_events_per_campaign']):
            raise AssistanceUnavailable('Teacher event limit reached for ' + operator)
        event = {'operator': operator, 'event_id': event_id, 'request_sha256': signature,
                 'status': 'started', 'reserved_output_tokens': None, 'started_at': time.time()}
        doc['events'][identity] = event
        write_json(directory / 'request.json', request)
        write_json(self.path, doc)
        started = time.monotonic()
        try:
            result = compute()
        except BaseException as exc:
            event.update(error_type=type(exc).__name__, error=str(exc)[:600],
                         wall_seconds=time.monotonic() - started)
            write_json(self.path, doc)
            raise
        records = result.get('records', [])
        usage = [r.get('usage', {}) for r in records]
        event.update(status='complete', wall_seconds=time.monotonic() - started,
                     input_tokens=sum(u.get('prompt_tokens', 0) for u in usage),
                     output_tokens=sum(u.get('completion_tokens', 0) for u in usage),
                     usage_complete=all('prompt_tokens' in u and 'completion_tokens' in u for u in usage),
                     calls=len(records))
        result['cost'] = {k: event[k] for k in ('wall_seconds', 'input_tokens', 'output_tokens',
                                               'usage_complete', 'reserved_output_tokens', 'calls')}
        write_json(result_path, result)
        event['result_sha256'] = file_sha256(result_path)
        write_json(self.path, doc)
        return result
