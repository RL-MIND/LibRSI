"""Frozen BFCL RSI controller: improve -> propose -> paired selection -> commit -> observational audit."""

# Establish output containment before importing third-party runtimes.
if __name__ == '__main__':
    import sys as _sys
    _sys.dont_write_bytecode = True
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parent))
    from project_paths import initialize as _initialize_output_boundary
    _initialize_output_boundary()
    from modeling.student import bootstrap_cli as _bind_student
    _bind_student()
    from project_paths import validate_cli_outputs as _validate_cli_outputs
    _validate_cli_outputs('--output')

import argparse
import copy
import fcntl
import json
import time
import httpx
from pathlib import Path
import sys
if (Path(__file__).resolve().parent.parent / "librsi").is_dir():
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from librsi.api import Context
from librsi.runtime import Components, OperatorDeclined

from common import (BASE_MODEL_NAME, PROJECT, digest, file_sha256,
                    read_json, read_jsonl, write_json, write_jsonl)
from controller import attribution, failure_analyzer, meta_scheduler
from controller.reporting import preparation_report, selection_metrics
from controller import policy_revisor, selector
from controller.stage_journal import run_once
from controller.final_settlement import settle_final_policy
from learning.trajectories import validate_pool
from harness import attempts as attempts_lib
from harness import confirmation, evaluator, manager
from infra import InfraError, InspectionRequired
from modeling import client as model_client
from operators import data_rsi, harness_rsi, model_rsi, nested_rsi
from controller import nested_search
from controller import assistance_protocol, model_advice
from controller import iteration_audit
from policy import PolicyState, RevisionError
from strategies.meta_policy import Bandit
from strategies.model_policy import FAILURE_TYPES, qualify
from evaluation import runner


def code_signature():
    files = {}
    for path in sorted(PROJECT.rglob('*.py')):
        if any(part in path.relative_to(PROJECT).parts
               for part in ('.venv', '__pycache__', 'runs', 'adapters', 'experiment')):
            continue
        files[str(path.relative_to(PROJECT))] = file_sha256(path)
    # All configs are signed (not just the one hard-coded file): a config that
    # changes must open a new run directory, whichever file the run uses.
    for path in sorted((PROJECT / 'configs').glob('*.json')):
        files[str(path.relative_to(PROJECT))] = file_sha256(path)
    package = PROJECT.parent / "librsi"
    if package.is_dir():
        for path in sorted(package.rglob("*.py")):
            files["librsi/" + path.relative_to(package).as_posix()] = file_sha256(path)
    return digest(files)


def task_key(domain, task_id):
    return f"{domain}|{task_id}"


def record_failures(results, task_failures):
    """Accumulate the failure types each task has exhibited across rounds.
    Qualification needs evidence that the pool covers >=2 failure types, and
    an admitted sample counts only when its task previously had that observed
    label. Verified policy failures count even when the benchmark passed;
    the violating episode itself remains excluded by extraction."""
    from learning.learning_feedback import learning_view
    for result in map(learning_view, results):
        if result['resolved']:
            continue
        key = task_key(result['domain'], result['task_id'])
        for label in result.get('failure_labels') or []:
            if label in FAILURE_TYPES:
                bucket = task_failures.setdefault(key, {})
                bucket[label] = bucket.get(label, 0) + 1


from learning.ordered_pool import load as load_learning_pool, save as save_learning_pool


def historical_labels(row, task_failures):
    return sorted(task_failures.get(task_key(row['domain'], row['task_id']), {}))


def harvest(step, training, improve_rows, pool_path, task_failures,
            run_root=None, qualification=None, strict=False):
    """Fold this round's verified episodes into the pool."""
    existing = load_learning_pool(pool_path) if pool_path and Path(pool_path).exists() else []
    merged = {s['sample_id']: s for s in existing}
    added = 0
    if run_root is not None:
        for demonstration in sorted((Path(run_root) / 'harness-demonstrations').glob('*.jsonl')):
            for sample in read_jsonl(demonstration):
                merged.setdefault(sample['sample_id'], sample)
    samples = list(merged.values())
    validate_pool(samples, improve_rows)
    from learning.pool_dedup import deduplicate
    samples, dedup = deduplicate(samples, qualification, strict=strict)
    write_json(step / 'pool-deduplication.json', dedup)
    existing_ids = {s['sample_id'] for s in existing}
    added = sum(s['sample_id'] not in existing_ids for s in samples)
    new_pool = step / 'training-pool.jsonl'
    save_learning_pool(new_pool, samples)
    return str(new_pool), len(samples), added


def _load_policy_state(output, config, saved=None):
    """Resume the evolving policy from the checkpoint if present, else the
    run's policy_state.json, else seed it (which reproduces the pre-policy
    behaviour byte-for-byte)."""
    if saved and saved.get('policy_state'):
        return PolicyState(saved['policy_state'])
    path = output / 'policy_state.json'
    if path.exists():
        return PolicyState.load(path)
    state = PolicyState.seed(config)
    state.write(path)
    return state


def _observe_bayesian_outer(config, output, record):
    """Replay committed history after a crash between checkpoint and observation."""
    from controller import decision_router
    from controller.belief_events import outer_success
    decision = record.get('bayes_decision')
    if not decision:
        raise InspectionRequired('V3 history lacks its committed operator decision')
    success = outer_success(record, evidence_aware=decision_router.tree_enabled(config))
    reason = 'outer_accepted' if success is True else record.get('reason', 'outer_rejected')
    if success is None and decision_router.tree_enabled(config):
        reason = ((record.get('nested') or {}).get('stop_reason') or
                  record.get('session_stop_reason') or reason)
    outcome = decision_router.observe(config, output, decision, success,
        reason=reason,
        evidence={'iteration': record['iteration'], 'accepted': record['accepted']})
    if decision_router.tree_enabled(config):
        from controller.decision_evidence import record_formal_measurements
        record_formal_measurements(config, output, record,
            learn_outer=record.get('librsi_native_selector', True),
            learn_inner=record.get('librsi_native_operator', True))
    return outcome


from librsi.experiment_timing import timed_experiment


@timed_experiment
def run(config, output):
    from librsi.operator_v1.readiness import require_live_readiness
    require_live_readiness(config)
    from librsi.deployment import assert_execution_allowed
    assert_execution_allowed()
    from project_paths import output_path
    output = output_path(output, label='run output')
    output_path(config['data'], label='mutable run partition')
    from benchmarks.bfcl_profile import validate as validate_profile
    validate_profile(config)
    from controller.experiment_arms import validate_entry
    from controller.service_lease import service_lease
    validate_entry(config, output)
    with service_lease(config, output):
        if assistance_protocol.use_session_engine(config) or config.get('inference_mode') == 'student_only':
            from controller.call_meter import CallMeter, activate
            from controller.experiment_costs import execution_cost, safe_report
            meter = CallMeter(Path(output) / 'calls.json', None)
            try:
                with activate(meter), meter.phase('production'):
                    return _run(config, output)
            finally:
                safe_report(Path(output) / 'cost-summary.json', lambda: execution_cost(output))
                if assistance_protocol.is_v4(config):
                    from controller import decision_router
                    safe_report(Path(output) / 'scheduler-summary.json', lambda: selector.decision_summary(output))
                    if decision_router.tree_enabled(config):
                        safe_report(Path(output) / 'bayesian-learning-summary.json',
                                    lambda: decision_router.store(config, output).learning_summary())
        return _run(config, output)


def _run(config, output):
    from modeling.student import assert_runtime
    assert_runtime(config)
    from controller.rule_protocol import mode as rule_mode
    from controller.state_assets import fingerprint
    nested_search.validate_config(config)
    observe_audit = iteration_audit.enabled(config)
    revision_mode = rule_mode(config)
    if config.get('data_service'):
        model_client.configure_teacher(config['data_service'])
    if config.get("acceptance_rule", "significance") not in ("significance", "net_improvement"):
        raise ValueError("Unknown acceptance_rule")
    confirmation_scope = config.get('gate_confirmation_scope', 'full')
    if confirmation_scope not in ('full', 'discordant'):
        raise ValueError('Unknown gate_confirmation_scope')
    configured_reruns = config.get('gate_confirm_reruns', 2)
    if type(configured_reruns) is not int or configured_reruns < 0 or configured_reruns % 2:
        raise ValueError('gate_confirm_reruns must be a nonnegative even integer')
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    components = Components(config, output)
    if (output.parent / 'frozen-plan.json').exists():
        from controller.frozen_campaign import verify
        verify(output.parent, config)
    if config.get('serving_requirements'):
        try:
            serving_profile = model_client.verify_serving_profile(config['serving_requirements'])
            write_json(output / 'serving-profile.json', serving_profile)
            if config.get('bfcl_only'):
                from modeling.service_probe import check_generation
                check_generation(config, output / 'service-preflight.json')
        except (model_client.ServiceIdentityError, httpx.HTTPError, ValueError) as exc:
            write_json(output / 'status.json', {'status': 'PAUSED_RESOURCE',
                'phase': 'service_preflight', 'error': str(exc)[:1200],
                'note': 'No baseline scoring or iteration started by this invocation.'})
            raise
    signature = {'config': config, 'code_sha256': code_signature()}
    signature_path = output / 'experiment.json'
    if signature_path.exists() and read_json(signature_path) != signature:
        raise ValueError('Code or config changed; use a new run directory')
    write_json(signature_path, signature)
    partition = Path(config['data'])
    manifest = read_json(partition / 'manifest.json')
    for name, sha in manifest['sha256'].items():
        if file_sha256(partition / name) != sha:
            raise ValueError('Partition content changed after isolation audit')
    if 'domains' in config:
        from learning.scope import load_partition
        load_partition(config)
    improve = read_jsonl(partition / 'improve.jsonl')
    selection = read_jsonl(partition / 'selection.jsonl')

    versions = output / 'harness' / 'versions'
    state = {'model': BASE_MODEL_NAME,
             'harness': str(manager.save_version(versions,
                                                 manager.initial_artifact()).resolve()),
             'data_version': 0, 'recipe': None}
    checkpoint_path = output / 'controller-state.json'
    saved = read_json(checkpoint_path) if checkpoint_path.exists() else {}
    if config.get('initial_data_pool') and config.get('bootstrap'):
        raise ValueError('Choose explicit base-model data initialization OR accepted-state bootstrap')
    if not saved and config.get('initial_data_pool'):
        from controller.initial_data import load as load_initial_data
        saved = load_initial_data(config, output, improve, state)
    if not saved and config.get('bootstrap'):
        from controller.bootstrap import load_bootstrap
        saved = load_bootstrap(config['bootstrap'], output, improve)
    state = saved.get('state', state)
    policy_state = _load_policy_state(output, config, saved)
    if assistance_protocol.use_session_engine(config):
        profile = assistance_protocol.settings(config)
        arm_identity = {
            'schema_version': profile['protocol_version'], 'experiment_arm': profile['experiment_arm'],
            'execution_role': profile['execution_role'], 'seed': config['seed'],
            'code_sha256': signature['code_sha256'], 'config_sha256': digest(config),
            'partition_sha256': digest(manifest['sha256']),
            'harness_feedback_mode': profile['harness_feedback_mode'],
            'model_recipe_mode': profile['model_recipe_mode'],
            'scheduler_rule_evolution': profile['scheduler_rule_evolution'],
            'budget': {'operator_assistance': profile, 'nested_rsi': config['nested_rsi']},
            'resources': 'Student endpoint lease; shared training lease for explicit multi-seed suites'}
        arm_path = output / 'arm-manifest.json'
        if arm_path.exists():
            previous = read_json(arm_path)
            if any(previous.get(k) != v for k, v in arm_identity.items()):
                raise ValueError('V2 arm manifest changed; use a fresh run directory')
        else:
            assets = fingerprint(state)
            formal = {k: v for k, v in state.items()
                      if k not in ('harness', 'adapter_path', 'data_path', 'model')}
            if not state.get('adapter_path'):
                formal['base_model_name'] = state['model']
            write_json(arm_path, {**arm_identity,
                'initial_state_sha256': digest({'formal': formal, 'assets': assets}),
                'initial_assets': assets, 'initial_policy_sha256': policy_state.digest})
    policy = Bandit(['model', 'harness', 'data'], saved.get('meta_policy'),
                    scheduler=policy_state.get('scheduler'))
    hp = Bandit(['prompt_update', 'workflow_update', 'tool_update',
                 'context_update', 'verification_update', 'memory_update'],
                saved.get('harness_policy'))
    history = saved.get('history', [])
    for committed in history:
        components.observe(committed)
    if assistance_protocol.uses_bayesian_routing(config):
        for committed in history:
            _observe_bayesian_outer(config, output, committed)
    pending_operator = saved.get('pending_operator')
    pool_path = saved.get('training_pool')
    recipe_history = saved.get('recipe_history', [])
    task_failures = saved.get('task_failures', {})
    harness_attempts = saved.get('harness_attempts', [])
    advice_queue = saved.get('model_advice_requests', model_advice.empty())

    # Two-axis term state (the rule-revision axes live ABOVE the base loop).
    term_len = int(config.get('term_iterations', 8))
    snapshot_state = saved.get('snapshot_state')  # the policy that ran the
                                                   # previous term, for retain
    prev_term_gain = saved.get('prev_term_gain')
    final_rule_settlement = saved.get('final_rule_settlement')

    from controller.evaluation_recovery import EvaluationRecovery
    recovery = EvaluationRecovery(config.get('evaluation_recovery'), output)

    def evaluated(rows, current, directory, temperature=None, repeat_id=None):
        effective = dict(config)
        if repeat_id is not None:
            effective['_attempt'] = repeat_id
        if temperature is not None:
            effective['_temperature'] = temperature
        recovered = recovery.recover(rows, current, effective, directory)
        if recovered is not None:
            return recovered
        result = runner.evaluate(rows, current, effective, directory)
        if config.get('robust_gate') and any(r.get('split_role') != 'improve' for r in rows):
            if any(r.get('error') for r in result['results']):
                raise InfraError('Held-out execution error; cannot count it as a candidate failure')
        return result

    def score(current):
        return evaluated(selection, current,
                         output / 'selection' / digest(current)[:16])

    def persist():
        # A paused, uncommitted iteration is purged on resume. Keep the pool
        # referenced by its checkpoint outside that disposable directory.
        committed_pool = None
        if pool_path:
            committed_pool = output / 'checkpoint-pools' / (file_sha256(pool_path) + '.jsonl')
            if not committed_pool.exists():
                save_learning_pool(committed_pool, load_learning_pool(pool_path))
        write_json(checkpoint_path,
                   {'state': state, 'meta_policy': policy.state,
                    'harness_policy': hp.state,
                    'training_pool': str(committed_pool) if committed_pool else None,
                    'history': history, 'recipe_history': recipe_history,
                    'pending_operator': pending_operator,
                    'task_failures': task_failures,
                    'harness_attempts': harness_attempts,
                    'model_advice_requests': advice_queue,
                    'policy_state': policy_state.doc,
                    'snapshot_state': snapshot_state,
                    'prev_term_gain': prev_term_gain,
                    'final_rule_settlement': final_rule_settlement})
        write_json(output / 'history.json', history)
        if history and history[-1].get('candidate_batch'):
            from controller.candidate_batch import freeze
            last = history[-1]
            batch = last['candidate_batch']
            freeze(output / 'iterations' / f"{last['iteration']:03d}" / 'selection-batch' / 'commit.json', {
                'batch_id': batch['batch_id'], 'winner_id': batch['winner_id'],
                'state_sha256': digest(last['state']), 'accepted': last['accepted'],
                'authority': 'controller-state.json committed history'})
        if config.get('improvement_experience', False):
            from controller.experience import sync
            sync(output / 'improvement-experience.json', history)
        policy_state.write(output / 'policy_state.json')

    def audit_committed_iteration():
        if not observe_audit or not history:
            return
        last = history[-1]
        # Recursive generations inherit earlier history, not earlier audit
        # work. Only a locally committed iteration may be observed/resumed.
        if not (output / 'iterations' / f"{last['iteration']:03d}").is_dir():
            return
        try:
            iteration_audit.observe(config, output, last, runner.evaluate)
        except InspectionRequired as exc:
            write_json(output / 'status.json', {
                'status': 'PAUSED_INSPECTION', 'phase': 'iteration_audit',
                'iteration': last['iteration'], 'error': str(exc)})
            raise

    # The checkpoint is authoritative even if a crash interrupted a derived ledger write.
    if config.get('improvement_experience', False):
        from controller.experience import sync
        sync(output / 'improvement-experience.json', history)

    # A V3 decision is committed before preparation.json. Preserve its original
    # improve/diagnosis/controller journals even in that crash window: archiving
    # them would regenerate evidence for an already frozen Bayesian decision.
    # Incomplete stages resume through their existing request-bound journals.
    # Legacy runs retain their pre-preparation regeneration policy.
    import shutil
    inflight = output / 'iterations' / f'{len(history):03d}'
    from modeling.generation_failure import policy as generation_policy
    if (inflight.exists() and not (inflight / 'preparation.json').exists()
            and not assistance_protocol.uses_bayesian_routing(config)
            and generation_policy() is None):
        try:
            archive = output / 'abandoned-iterations'
            archive.mkdir(exist_ok=True)
            n = len(list(archive.iterdir()))
            inflight.rename(archive / f'{inflight.name}-attempt-{n:05d}')
        except (FileNotFoundError, OSError):
            # alluxio ghost entries return True for exists() yet vanish on
            # delete; treat as already purged unless real files remain
            if inflight.exists() and any(inflight.iterdir()):
                raise

    from controller.state_assets import fingerprint
    if (output / 'frozen.json').exists():
        old_frozen = read_json(output / 'frozen.json')
        if old_frozen.get('state_assets') is not None and old_frozen['state_assets'] != fingerprint(
                state, pool_path, output / 'synthetic/registry.jsonl'):
            raise ValueError('Frozen state assets changed; refusing resume')
    try:
        baseline = score(state)
    except (InfraError, model_client.ServiceIdentityError, httpx.HTTPError) as exc:
        write_json(output / 'status.json', {
            'status': 'PAUSED_INSPECTION' if isinstance(exc, InspectionRequired) else 'PAUSED_RESOURCE',
            'phase': 'initial_selection', 'error': str(exc)[:600],
            'note': 'Completed hash-bound tasks are retained; resume only missing tasks with unchanged inputs.'})
        persist()
        raise
    status_path = output / 'status.json'
    if status_path.exists() and read_json(status_path).get('phase') == 'initial_selection':
        write_json(status_path, {'status': 'running', 'phase': 'initial_selection_complete'})
    if not (output / 'baseline.json').exists():
        from controller.reporting import primary_selection_score
        write_json(output / 'baseline.json',
                   {'state': state, 'selection_score': baseline['score'],
                    'selection_score_aggregation': 'micro_task_mean',
                    'selection_primary_score': primary_selection_score(baseline, config, selection),
                    'selection_primary_score_aggregation': 'source_balanced_group_mean',
                    'selection_metrics': selection_metrics(baseline, config, selection),
                    'by_domain': baseline['by_domain'],
                    'evaluation_attempt': baseline.get('evaluation_attempt'),
                    'evaluation_request_sha256': baseline.get('evaluation_request_sha256'),
                    'state_assets': fingerprint(state)})
    if observe_audit and not history:
        # Exactly once before global iteration 1, never at generation handoffs.
        try:
            iteration_audit.observe_baseline(config, output, state, runner.evaluate)
        except InspectionRequired as exc:
            write_json(output / 'status.json', {
                'status': 'PAUSED_INSPECTION', 'phase': 'baseline_audit', 'error': str(exc)})
            raise
    # Recover a crash after the decision checkpoint but before its audit
    # receipt. A completed observation is reused without another model call.
    audit_committed_iteration()
    for iteration in range(len(history), config['iterations']):
        step = output / 'iterations' / f'{iteration:03d}'
        step.mkdir(parents=True, exist_ok=True)
        started = time.monotonic()
        sched = policy_state.get('scheduler')
        from policy.state import validate_field
        validate_field('scheduler', 'gate_confirm_reruns', sched['gate_confirm_reruns'])
        cost_weight = float(sched['cost_weight'])
        if assistance_protocol.uses_bayesian_routing(config) and cost_weight != 0:
            raise ValueError('V3 frozen scheduler must not introduce cost rewards')
        # Both fresh and resumed iterations dispatch with qualification from
        # the accepted pool, never the in-progress data preparation pool.
        q = sched['qualification']
        accepted_pool = state.get('data_path')
        model_qualification = (qualify(read_jsonl(accepted_pool), q['min_samples'], q['min_tasks'],
                                      q['min_domains'], q['min_failure_types'])
                               if accepted_pool and Path(accepted_pool).is_file()
                               else {'qualified': False, 'reason': 'no accepted data pool'})
        write_json(step / 'model-qualification.json', model_qualification)
        preparation_path = step / 'preparation.json'
        if preparation_path.exists():
            prepared = read_json(preparation_path)
            if (prepared['state_sha256'] != digest(state)
                    or prepared['policy_sha256'] != digest(policy_state.doc)
                    or prepared['history_sha256'] != digest(history)
                    or file_sha256(prepared['pool_path']) != prepared['pool_sha256']):
                raise ValueError('In-flight preparation identity changed; refusing recovery')
            if pending_operator is not None and pending_operator != prepared['operator']:
                raise ValueError('Pending operator differs from prepared iteration')
            training_summary = prepared['training_summary']
            subset = prepared.get('improve_rows', improve)
            pool_path, pool_size, added = prepared['pool_path'], prepared['pool_size'], prepared['added']
            qualification, diagnosis = prepared['qualification'], prepared['diagnosis']
            operator = prepared['operator']
            q = sched['qualification']
            if pending_operator is None:
                # Crash after preparation commit but before controller persist.
                task_failures = copy.deepcopy(prepared['task_failures'])
        else:
            write_json(step / 'input-state.json', {
                'iteration': iteration, 'state': state, 'state_sha256': digest(state),
                'training_pool_sha256': file_sha256(pool_path) if pool_path else None})
            from librsi.operator_v1.protocol import enabled as operator_v1_enabled
            if operator_v1_enabled(config):
                # No task execution, oracle feedback, harvesting, or model diagnosis
                # before entry into the single fixed operator.
                subset = improve
                training_summary = {'results': [], 'complete': True, 'input_tokens': 0, 'output_tokens': 0,
                                    'phase': 'outer_improve_removed_operator_v1'}
                if not pool_path:
                    empty_pool = step / 'empty-parent-pool.jsonl'
                    write_jsonl(empty_pool, [])
                    pool_path = str(empty_pool)
                samples = read_jsonl(pool_path)
                pool_size, added = len(samples), 0
                qualification = model_qualification
                diagnosis = {'counts': {}, 'testable_hypotheses': [],
                             'source': 'operator_owned_improve_only'}
                if len(config['operators']) != 1:
                    raise ValueError('operator-v1 requires one fixed operator')
                eligible = list(config['operators'])
                feasibility = {eligible[0]: {'available': True, 'reason': 'fixed_operator_v1'}}
                write_json(step / 'outer-improve-removed.json', {
                    'protocol': 'operator-v1', 'executed_tasks': 0,
                    'harvested_samples': 0, 'diagnosis_model_calls': 0})
            else:
                from controller.learning_schedule import sample_for_run as sample_improve
                subset, sampling = sample_improve(
                    improve, iteration, config.get('improve_bfcl_tasks', 0), config['seed'], run_root=output, step=step)
                write_json(step / 'improve-sampling.json', sampling)
                training_summary = evaluated(subset, state, step / 'improve',
                                             temperature=config['production_temperature'])
                training = {'rows': subset, 'summary': training_summary}
                record_failures(training_summary['results'], task_failures)
                pool_path, pool_size, added = harvest(step, training, improve, pool_path,
                                                      task_failures, run_root=output,
                                                      qualification=sched['qualification'],
                                                      strict=assistance_protocol.is_v4(config))
                samples = read_jsonl(pool_path)
                q = sched['qualification']
                qualification = qualify(samples, q['min_samples'], q['min_tasks'],
                                        q['min_domains'], q['min_failure_types'])
                write_json(step / 'qualification.json', qualification)
                availability_context = Context(state, {}, improve, config, iteration,
                    config['seed'] + iteration, step, history=history, working_pool=pool_path,
                    qualification=qualification, model_qualification=model_qualification,
                    _legacy={'run_root': output, 'model_policy': policy_state.get('model'), 'q': q})
                feasibility = components.availability(availability_context, config['operators'])
                eligible = components.eligible(availability_context, feasibility)
                write_json(step / 'operator-feasibility.json', feasibility)
                if not eligible:
                    write_json(output / 'status.json', {'status': 'PAUSED_NO_ELIGIBLE_OPERATOR',
                        'iteration': iteration, 'configured_operators': config['operators'],
                        'note': 'No configured operator can run on this formal context. Data must qualify before Model.'})
                    persist()
                    raise InspectionRequired('No eligible configured operator; no implicit Data dispatch')
                diagnosis = run_once(step / 'stages' / 'diagnosis',
                                     {'state_digest': digest(state), 'model': state['model'],
                                      'improve_digest': digest(training_summary['results'])},
                                     lambda: failure_analyzer.analyze(
                                         training_summary['results'], step / 'diagnosis.json',
                                         client_model=state['model'],
                                         generate_summary=not (config.get('inference_mode')=='student_only' and (config.get('librsi') or {}).get('selector',{}).get('name') in ('harness_only','model_only'))))
            from controller.experience import prompt_view
            experience_view = prompt_view(history) if config.get('improvement_experience', False) else []
            decision_config = {**config, '_operator_feasibility': feasibility}
            from controller import decision_router
            if decision_router.tree_enabled(config):
                from controller.decision_evidence import outer_context, runtime_context
                observed_context = runtime_context(state, training_summary, pool_path, history, iteration)
                decision_config['_bayesian_runtime_context'] = observed_context
                decision_config['_bayesian_observed_context'] = outer_context(
                    state, diagnosis, qualification, history, observed_context)
            operator = pending_operator or run_once(step / 'stages' / 'controller',
                                {'diagnosis_digest': digest(diagnosis),
                                 'model': state['model'],
                                 'policy': policy.state, 'eligible': eligible,
                                 'history_digest': digest(history),
                                 'seed': config['seed'] + iteration},
                                lambda: components.select(Context(state, diagnosis, improve,
                                    decision_config, iteration, config['seed'] + iteration, step,
                                    history=history, working_pool=pool_path, qualification=qualification,
                                    _legacy={'policy': policy, 'scheduler': sched,
                                             'experience': experience_view, 'run_root': output}), eligible))
            write_json(preparation_path, {
                'state_sha256': digest(state), 'policy_sha256': digest(policy_state.doc),
                'history_sha256': digest(history), 'training_summary': training_summary,
                'pool_path': str(pool_path), 'pool_sha256': file_sha256(pool_path),
                'pool_size': pool_size, 'added': added, 'qualification': qualification,
                'diagnosis': diagnosis, 'operator': operator, 'task_failures': task_failures,
                'improve_rows': subset})
        pending_operator = operator
        persist()
        execution_config = config
        from controller import decision_router
        if decision_router.contextual_enabled(config):
            from controller.decision_evidence import runtime_context
            execution_config = {**config, '_bayesian_runtime_context': runtime_context(
                state, training_summary, pool_path, history, iteration)}
        candidate = copy.deepcopy(state)
        suboperator = None
        info = None
        record = {'iteration': iteration, 'operator': operator,
                  'pool_size': pool_size, 'pool_added': added,
                  'qualified': qualification['qualified'],
                  'policy_version': policy_state.version,
                  'input_state_sha256': digest(state),
                  'diagnosis_sha256': digest(diagnosis),
                  'hypothesis_ids': [p['hypothesis_id'] for p in diagnosis.get('testable_hypotheses', [])]}
        record.update(components=components.spec,
                      librsi_native_selector=components.native('selector'),
                      librsi_native_operator=components.native(operator))
        if assistance_protocol.uses_bayesian_routing(config):
            record['bayes_decision'] = read_json(step / 'controller.json')['bayes_decision']
            if record['bayes_decision']['action'] != operator:
                raise InspectionRequired('Committed Bayesian operator differs from dispatch')
        if decision_router.contextual_enabled(config):
            record['bayesian_runtime_context'] = execution_config['_bayesian_runtime_context']
        advice_request, frozen_priorities, advice_context = None, None, None
        if (operator == 'model' and assistance_protocol.enabled(config, 'model')
                and not assistance_protocol.use_session_engine(config)):
            advice_context = model_advice.context(state, config, policy_state.get('model'), manifest)
            advice_request, frozen_priorities = model_advice.claim(
                advice_queue, advice_context, diagnosis, policy_state.get('model'), iteration)
            record['proposal_source'] = 'teacher_recipe' if advice_request else 'student_initial'
            record['model_context_sha256'] = advice_context
            if advice_request:
                record['advice_request_id'] = advice_request['request_id']
            persist()

        # A1: an infra failure anywhere in the candidate lifecycle retries once
        # (idempotent: journaled stages return cached results, finished
        # trainings are marker-skipped) and then pauses the run. It must not
        # reach the bandit or be recorded as the operator's verdict.
        infra_attempt = 0
        data_cache = {}
        component_parent = dict(state)
        data_info = None
        # The callback advances the durable pool, not this attempt's input identity.
        data_input_pool = pool_path

        def save_data_progress(path):
            nonlocal pool_path
            pool_path = path
            persist()

        try:
            while True:
                try:
                    context = Context(state, diagnosis, improve, execution_config, iteration,
                        config['seed'] + iteration, step, history=history,
                        working_pool=data_input_pool, qualification=qualification,
                        model_qualification=model_qualification,
                        _legacy={'cache': data_cache, 'record': record, 'run_root': output,
                            'task_failures': task_failures, 'data_policy': policy_state.get('data'),
                            'harness_policy': policy_state.get('harness'), 'model_policy': policy_state.get('model'),
                            'q': q, 'recipe_history': recipe_history, 'save_data_progress': save_data_progress,
                            'subset': subset, 'harness_attempts': harness_attempts,
                            'policy_version': policy_state.version, 'advice_request': advice_request,
                            'frozen_priorities': frozen_priorities})
                    proposal = components.improve(operator, context)
                    candidate, info = proposal.candidate, proposal.metadata
                    data_info = data_cache.get('data_info')
                    suboperator = info.get('suboperator') if operator == 'harness' else None
                    record['suboperator'] = suboperator
                    record['derivation'] = info.get('derivation')
                    gated = operator in ('model', 'harness', 'data')
                    if gated:
                        from controller import candidate_batch as batches
                        batch_receipt = None
                        if components.native(operator) and batches.enabled(config, operator):
                            if not info.get('candidate_batch'):
                                raise InspectionRequired('Batch operator did not return frozen finalists')
                            chosen, result, batch_receipt = batches.compare(
                                state, info['candidate_batch']['candidates'], selection,
                                config, sched, step / 'selection-batch', iteration, evaluated,
                                operator=operator)
                            candidate = chosen['state']
                            summary = copy.deepcopy(info['nested'])
                            summary.update(selected_candidate=candidate, selected_info=chosen['info'])
                            summary['candidate_batch'] = batch_receipt
                            info = {**chosen['info'], 'nested': summary}
                            record['nested'] = summary
                            record['candidate_batch'] = batch_receipt
                            record['derivation'] = info.get('derivation')
                            suboperator = info.get('suboperator') if operator == 'harness' else None
                            record['suboperator'] = suboperator
                            reference, after = result['reference'], result['after']
                            gate, raw_gate = result['gate'], result['raw_gate']
                            confirm_record = result['confirmation']
                            ref_tokens = (batch_receipt['output_tokens'] - after['output_tokens']
                                          - (confirm_record.get('output_tokens') or 0))
                        else:
                            paired_repeats = None
                            if (confirmation_scope == 'full' and sched['gate_confirm_reruns']
                                    and config.get('parallel_evaluation', {}).get('enabled')):
                                from controller.parallel_seeds import seed_pool
                                def measure_pair(index):
                                    measured = {}
                                    order = ('baseline', 'candidate') if index % 2 == 0 else ('candidate', 'baseline')
                                    for side in order:
                                        current = state if side == 'baseline' else candidate
                                        directory = (step / ('gate-' + side) if index == 0 else
                                                     step / 'gate-confirm' / f'{side}-{index-1}')
                                        measured[side] = evaluated(selection, current, directory,
                                            repeat_id=None if index == 0 else f'confirmation-{index-1}')
                                    return measured
                                count = 1 + sched['gate_confirm_reruns']
                                with seed_pool(config, step / 'gate-parallel-seeds', count) as mapped:
                                    paired_repeats = mapped(measure_pair, range(count))
                            # C2 (configurable; the meta scheduler decides):
                            # measure the baseline FRESH, immediately before the
                            # candidate, so both sides share the engine window.
                            if paired_repeats is not None:
                                reference, after = paired_repeats[0]['baseline'], paired_repeats[0]['candidate']
                                ref_tokens = reference['output_tokens']
                            elif sched['gate_fresh_baseline'] or confirmation_scope == 'full':
                                reference = evaluated(selection, state,
                                                      step / 'gate-baseline')
                                ref_tokens = reference['output_tokens']
                                after = evaluated(selection, candidate,
                                                  step / 'gate-candidate')
                            else:
                                reference = baseline
                                ref_tokens = 0
                                after = score(candidate)
                            raw_gate = evaluator.paired_gate(reference, after,
                                                             config['acceptance_alpha'],
                                                             acceptance_rule=config.get('acceptance_rule', 'significance'))
                            # Repeat the configured task scope with paired seeds and
                            # majority-vote. Full coverage is the default.
                            reruns = sched['gate_confirm_reruns']

                            def side_rerun(rows_subset, side, attempt):
                                if paired_repeats is not None:
                                    return paired_repeats[attempt + 1][side]
                                current = state if side == 'baseline' else candidate
                                return evaluated(
                                    rows_subset, current,
                                    step / 'gate-confirm' / f'{side}-{attempt}',
                                    repeat_id=f'confirmation-{attempt}')

                            gate, confirm_record = confirmation.confirm_gate(
                                raw_gate, reference, after, selection, side_rerun,
                                output=step / 'gate-confirm' / 'confirmation.json',
                                reruns=reruns, scope=confirmation_scope,
                                parallel_config={} if paired_repeats is not None else config)
                            if config.get('robust_gate'):
                                from benchmarks.robust_gate import selection as robust_selection
                                robust = robust_selection(selection, reference, after, confirm_record, config, iteration)
                                gate = {**gate, 'accepted': robust['accepted'], 'delta': robust['delta'],
                                        'acceptance_rule': robust.get('acceptance_rule', 'source_balanced_cluster_bootstrap'), 'robust': robust}
                        cost_units = (training_summary['output_tokens']
                                      + (data_info or {}).get('output_tokens', 0)
                                      + (record.get('nested', {}).get('cost', {}).get('output_tokens', 0))
                                      + ref_tokens
                                      + after['output_tokens']
                                      + (confirm_record.get('output_tokens') or 0)
                                      ) / 10000 + (time.monotonic() - started) / 60
                        gain = gate['delta'] if gate['accepted'] else 0.0
                        reward = policy.update(operator, gain, cost_units,
                                               cost_weight)
                        # External Harness methods own their internal search and
                        # may use names outside DeciCo's fixed suboperator set.
                        if suboperator and components.native('harness'):
                            hp.update(suboperator, gain, cost_units, cost_weight)
                        record.update({'accepted': gate['accepted'], 'gate': gate,
                                       'gate_raw': raw_gate,
                                       'gate_confirmation': {
                                           'reruns': confirm_record.get('reruns'),
                                           'scope': confirm_record.get('scope'),
                                           'mean_success_rate': confirm_record.get('mean_success_rate'),
                                           'measurements': confirm_record.get('measurements'),
                                           'discordant': confirm_record.get('discordant'),
                                           'note': confirm_record.get('note')},
                                       'selection_before': reference['score'],
                                       'gate_baseline_metrics': selection_metrics(reference, config, selection),
                                       'candidate_selection_metrics': selection_metrics(after, config, selection),
                                       'gate_baseline': reference['score'],
                                       'candidate_selection': after['score'],
                                       'reward': reward, 'cost_units': cost_units})
                        if record.get('nested'):
                            record['nested_outer'] = nested_rsi.outer_receipt(
                                step, operator, record['nested'], candidate, gate)
                        if gate['accepted']:
                            state, baseline = candidate, after
                            if operator == 'data' and not components.native(operator) and candidate.get('data_path'):
                                pool_path = candidate['data_path']
                        elif operator in ('model', 'data') and candidate['model'] != state['model']:
                            # B4: archive rejected LoRA before unload; the
                            # ephemeral /root tree later vanishes with it.
                            model_rsi.unload_adapter(
                                candidate['model'],
                                keep=output / 'rejected-adapters')
                            if operator == 'model':
                                record['model_failure_kind'] = 'outer_rejected'
                        if batch_receipt is not None:
                            batch_receipt['status'] = 'committed' if gate['accepted'] else 'completed_no_commit'
                            for entry in batch_receipt['candidates']:
                                entry['committed'] = entry['candidate_id'] == batch_receipt['winner_id']
                            if operator == 'model':
                                for trial in record['nested']['trials']:
                                    discarded = trial.get('candidate')
                                    if discarded and discarded['model'] != state['model']:
                                        model_rsi.unload_adapter(discarded['model'], keep=output / 'rejected-adapters')
                        if operator == 'harness':
                            attempts_lib.record(
                                harness_attempts, iteration, suboperator,
                                (info or {}).get('proposal'),
                                (info.get('derivation') or {}).get('evidence_refs'),
                                {'accepted': gate['accepted'],
                                 'gains': gate['gains'],
                                 'regressions': gate['regressions'],
                                 'p': gate['paired_one_sided_p']})
                        elif operator in ('model', 'data'):
                            # Recipe outcome is recorded only AFTER the gate —
                            # the history the next derivation reads must pair
                            # each recipe with its verdict, not just its fact.
                            recipe_history.append({
                                'recipe': candidate['recipe'],
                                'pool_sha256': info.get('pool_sha256'),
                                'operator': operator,
                                'derivation': (info or {}).get('derivation'),
                                'health': (info or {}).get('health'),
                                'gate': {'accepted': gate['accepted'],
                                         'gains': gate['gains'],
                                         'regressions': gate['regressions'],
                                         'p': gate['paired_one_sided_p']}})
                    break
                except (InfraError, model_client.ServiceIdentityError, httpx.HTTPError) as exc:
                    if isinstance(exc, InspectionRequired):
                        raise
                    # All operators share this lifecycle boundary. A proposal
                    # service outage must not become an invalid-candidate
                    # verdict merely because it happened before training.
                    if not isinstance(exc, InfraError):
                        exc = InfraError(f'candidate lifecycle service failure: {exc!r}')
                    infra_attempt += 1
                    record.setdefault('infra_errors', []).append(
                        {'attempt': infra_attempt, 'error': str(exc)[:400]})
                    if infra_attempt > int(sched['infra_retries']):
                        record['reason'] = 'paused_infrastructure'
                        record['generated_not_selected'] = attribution.generated_not_selected(
                            operator, info, None, None)
                        write_json(output / 'status.json', {
                            'status': 'PAUSED_RESOURCE',
                            'iteration': iteration, 'operator': operator,
                            'error': str(exc)[:600],
                            'infra_attempts': infra_attempt,
                            'note': ('Infrastructure failure; resumable by '
                                     'relaunching the same command (the in-flight '
                                     'iteration is restarted from its durable '
                                     'checkpoint).')})
                        persist()
                        raise exc
                    print(f'RSI iteration {iteration}: infra failure, retrying '
                          f'({infra_attempt}/{sched["infra_retries"]}): {str(exc)[:200]}',
                          flush=True)
        except InspectionRequired as exc:
            write_json(output / 'status.json', {
                'status': 'PAUSED_INSPECTION', 'iteration': iteration, 'operator': operator,
                'error': str(exc), 'note': 'Inspect incomplete artifacts; do not reset budgets or blindly relaunch training.'})
            persist()
            raise
        except OperatorDeclined as exc:
            record.update(accepted=False, reason=str(exc), status='inconclusive',
                          quality_rejected=False, reward=None, reward_observed=False,
                          selection_before=baseline['score'], selection_after=baseline['score'],
                          cost_units=(time.monotonic() - started) / 60)
        except nested_search.NoCandidate as exc:
            elapsed = (time.monotonic() - started) / 60
            cost = elapsed + exc.summary['cost']['output_tokens'] / 10000
            record.update(accepted=False, reason='inner_no_candidate', nested=exc.summary,
                          selection_before=baseline['score'], selection_after=baseline['score'],
                          cost_units=cost)
            resource_stop = exc.summary.get('stop_reason') in (
                'budget_exhausted', 'dispatch_budget_exhausted', 'needs_data',
                'insufficient_evidence', 'insufficient_target_or_control_tasks', 'no_supported_recipe')
            record['quality_rejected'] = not resource_stop
            record['reward'] = None if resource_stop else policy.update(operator, 0.0, cost, cost_weight)
            record['reward_observed'] = not resource_stop
            if assistance_protocol.use_session_engine(config):
                record['session_stop_reason'] = exc.summary['stop_reason']
                record['quality_rejected'] = exc.summary['stop_reason'] in (
                    'candidate_limit', 'transfer_rejected')
                if exc.summary['stop_reason'] == 'needs_data':
                    record['data_request'] = {'requested_by': 'model',
                        'evidence': exc.summary.get('stop_info', {}),
                        'pool_modified': False, 'dispatch': 'scheduler_decides'}
            if operator == 'model' and advice_context:
                trials = exc.summary.get('trials', [])
                if trials:
                    last = trials[-1]
                    if last.get('local') is not None and not last['local']['local_pass']:
                        record['model_failure_kind'] = 'inner_behavior_rejected'
                    elif last.get('info', {}).get('failure_kind') == 'training_health_rejected':
                        record['model_failure_kind'] = 'training_health_rejected'
        except (data_rsi.DataPreparationDeferred, model_rsi.EffectiveDataRejected) as exc:
            # No candidate was trained or accepted. Keep already validated data,
            # record the real cost, and permit another operator next iteration.
            elapsed = (time.monotonic() - started) / 60
            record.update({'accepted': False, 'reason': 'data_not_ready',
                           'error': str(exc)[:600], 'training_performed': False,
                           'selection_before': baseline['score'],
                           'selection_after': baseline['score'],
                           'cost_units': elapsed,
                           'reward': None, 'reward_observed': False, 'quality_rejected': False})
            write_json(step / 'data-deferred.json', {
                'reason': str(exc), 'training_pending': False,
                'retained_pool_sha256': file_sha256(pool_path) if pool_path else None,
                'note': 'No model candidate; validated data retained; continue operator scheduling.'})
        except data_rsi.DataPreparationPaused as exc:
            write_json(output / 'status.json', {
                'status': 'PAUSED_DATA_PREPARATION', 'iteration': iteration,
                'operator': operator, 'error': str(exc),
                'note': 'Resume this iteration; training is still pending.'})
            persist()
            raise
        except (ValueError, RuntimeError) as exc:
            if isinstance(exc, InfraError):
                raise  # pause path already wrote status and persisted
            # Preserve model replies and finish reasons before the exception
            # leaves scope; the history summary alone cannot diagnose failure.
            failure_path = step / 'invalid-candidate.json'
            write_json(failure_path, {
                'iteration': iteration, 'operator': operator,
                'student_model': state['model'],
                'error_type': type(exc).__name__, 'error': str(exc),
                'records': getattr(exc, 'records', []),
                'derivation': getattr(exc, 'derivation', None),
                'proposal': getattr(exc, 'proposal', None)})
            record['proposal_rejected'] = isinstance(exc, harness_rsi.ProposalRejected)
            record.update({'accepted': False, 'reason': 'invalid_candidate',
                           'failure_record': str(failure_path),
                           'error': str(exc)[:600],
                           'selection_before': baseline['score'],
                           'selection_after': baseline['score']})
            if (operator == 'data' and decision_router.contextual_enabled(config)
                    and isinstance(exc, assistance_protocol.TrainingHealthRejected)):
                # A health verdict can terminate training before a verified
                # consumption receipt exists. Pool membership alone cannot
                # identify a joint likelihood or justify source-level zeros.
                record['data_source_credit_status'] = {
                    'status': 'unattributed',
                    'reason': 'training_health_rejected_without_verified_consumption_chain',
                    'failure_code': exc.health['failure_code'],
                    'source_local_labels': 'unchanged',
                    'joint_formal_reward_observations': 0}
            policy.update(operator, 0, 1.0, cost_weight)
            if operator == 'harness':
                derivation = getattr(exc, 'derivation', None) or {}
                attempts_lib.record(
                    harness_attempts, iteration,
                    derivation.get('suboperator') or suboperator,
                    getattr(exc, 'proposal', None),
                    derivation.get('evidence_refs'),
                    {'invalid': str(exc)[:200],
                     'rejection_feedback': getattr(exc, 'feedback', None)})
            elif operator in ('model', 'data'):
                # Health-gate/eligibility rejections also enter the recipe
                # history (with the offending recipe when one was selected),
                # so the derivation sees "2e-5 trained hot and lost" as data.
                recipe_history.append({
                    'recipe': getattr(exc, 'recipe', None),
                    'pool_sha256': file_sha256(pool_path) if pool_path else None,
                    'operator': operator,
                    'invalid': str(exc)[:200]})
        if record.get('nested'):
            nested_rsi.inherit_local_experience(operator, record['nested'], harness_attempts, recipe_history)
        if advice_context:
            if advice_request:
                model_advice.resolve(advice_queue, advice_request['request_id'], record)
            elif record.get('model_failure_kind'):
                from controller.advice_evidence import model_evidence
                trials = record.get('nested', {}).get('trials', [])
                trial = trials[-1] if trials else {}
                evidence_info = {**(info or trial.get('info', {})), 'local': trial.get('local')}
                evidence = model_evidence(state, diagnosis, evidence_info, record, recipe_history)
                record['registered_advice_request'] = model_advice.register(
                    advice_queue, advice_context, record, evidence, config)
        if (config.get('data_admission') or {}).get('version') == 2 and operator == 'data':
            from controller.component_data_admission import admit
            state, admission = admit(component_parent, state, data_cache, record, config)
            record.update(admission)
            if admission['data_accepted']:
                pool_path = state['data_path']
        if operator == 'data':
            receipts = preparation_report(output / 'data-preparation' / f'{iteration:03d}')
            record['data_preparation'] = receipts
            record['pool_size_before_preparation'] = pool_size
            if 'readiness' in receipts:
                record['prepared_pool_size'] = receipts['readiness']['samples']
                record['prepared_pool_qualified'] = receipts['readiness'].get('qualified', False)
                record['prepared_pool_ready'] = receipts['readiness'].get('ready', False)
            data_info = {**(data_info or {}), 'preparation_receipts': receipts}
            from benchmarks.training_transition import adopt_pool
            state, transition_receipt = adopt_pool(state, output, iteration)
            if transition_receipt:
                record['independent_data_admission'] = transition_receipt
        record['selection_score_aggregation'] = 'micro_task_mean'
        record['current_selection_metrics'] = selection_metrics(baseline, config, selection)
        from controller.reporting import primary_selection_score
        record['current_selection_primary_score'] = primary_selection_score(baseline, config, selection)
        record['selection_primary_score_aggregation'] = 'source_balanced_group_mean'
        record['selection_comparison_status'] = 'completed' if record.get('gate') else 'not_run'
        record['candidate_selection_primary_score'] = (
            record.get('candidate_selection_metrics', {}).get('source_balanced_group_score')
            if record.get('gate') else None)
        record['generated_not_selected'] = attribution.generated_not_selected(
            operator, info, info if operator in ('model', 'data') else None,
            data_info if operator == 'data' else None,
            proposal_rejected=record.get('proposal_rejected', False))
        record['seconds'] = round(time.monotonic() - started, 1)
        record['state'] = state
        if assistance_protocol.uses_bayesian_routing(config):
            from controller.belief_events import outer_success
            record['bayes_outcome'] = outer_success(
                record, evidence_aware=decision_router.tree_enabled(config))
            if decision_router.tree_enabled(config):
                record['bayes_feedback_observed'] = record['bayes_outcome'] is not None
        history.append(record)
        pending_operator = None
        persist()
        if assistance_protocol.uses_bayesian_routing(config):
            _observe_bayesian_outer(config, output, record)
        components.observe(record)
        print('RSI iteration:', json.dumps(record, default=str)[:600], flush=True)

        # Decision, reward, timing and history are already committed. Audit
        # outcomes stay out of all learning and rule-proposal inputs.
        audit_committed_iteration()

        # ----- term boundary: revise the RULES instead of the system -----
        if revision_mode != 'frozen' and (iteration + 1) % term_len == 0 and (iteration + 1) < config['iterations']:
            policy_state, snapshot_state, prev_term_gain = _run_term_boundary(
                output, iteration, term_len, history, harness_attempts,
                recipe_history, policy_state, snapshot_state, prev_term_gain,
                state, diagnosis, proposal_only=revision_mode == 'propose_only', config=config)
            # the bandit reads schema-borne hyperparameters from the current
            # scheduler slice; pick them up after a meta revision.
            policy.bonus = policy_state.get('scheduler').get('bandit_bonus', policy.bonus)
            policy.softmax_temp = policy_state.get('scheduler').get(
                'bandit_softmax_temp', policy.softmax_temp)
            policy.uniform_floor = policy_state.get('scheduler').get(
                'bandit_uniform_floor', policy.uniform_floor)
            persist()

    model_advice.expire(advice_queue)
    persist()
    # A recursive campaign proposes from its completed production segment.
    # Journal this after the committed history: resume also handles a crash
    # between the last iteration and proposal generation.
    if config.get('rule_propose_at_end') and revision_mode == 'propose_only':
        last = len(history) - 1
        if last < 0 or len(history) % term_len:
            raise ValueError('Terminal proposal requires a complete nonempty term')
        final_diagnosis = read_json(output / 'iterations' / f'{last:03d}' / 'diagnosis.json')
        def terminal_proposal():
            _run_term_boundary(output, last, term_len, history, harness_attempts,
                               recipe_history, policy_state, None, None,
                               state, final_diagnosis, proposal_only=True, config=config)
            return {'completed': True}
        run_once(output / 'stages/terminal-rule-proposal',
                 {'history': digest(history), 'policy': policy_state.digest}, terminal_proposal)

    # Settle pending rules without proposing another untested revision.
    # The receipt and winning policy share a checkpoint for safe resume.
    if final_rule_settlement is None:
        if revision_mode == 'legacy':
            policy_state, final_rule_settlement = settle_final_policy(
                policy_state, snapshot_state, prev_term_gain, history, term_len)
        else:
            final_rule_settlement = {'decision': 'keep', 'reason': revision_mode,
                                     'settled_policy_digest': policy_state.digest,
                                     'automatic_rule_promotion': False}
        persist()
    write_json(output / 'final-rule-settlement.json', final_rule_settlement)
    frozen = {'baseline': read_json(output / 'baseline.json')['state'],
              'baseline_assets': read_json(output / 'baseline.json').get('state_assets'),
              'model_advice_requests': advice_queue,
              'history': history, 'final_state': state,
              'final_policy_state': policy_state.doc,
              'final_rule_settlement': final_rule_settlement,
              'code_sha256': signature['code_sha256'], 'config': config,
              'state_assets': fingerprint(state, pool_path, output / 'synthetic/registry.jsonl')}
    if assistance_protocol.use_session_engine(config):
        from controller.improver_trial import durable_hashes
        frozen['durable_state_sha256'] = digest(durable_hashes(output))
    write_json(output / 'frozen.json', frozen)
    if config.get('experiment_mode') == 'pilot':
        write_json(output / 'status.json', {
            'status': 'pilot_iterations_complete', 'iterations': len(history),
            'accepted': sum(r['accepted'] for r in history), 'final_state': state,
            'note': ('Iteration audit is observational only; sealed_test remains unopened.'
                     if observe_audit else 'Pilot checks training and selection gate only. Audit/sealed remain unopened.')})
        return
    audit = read_jsonl(partition / 'audit.jsonl')
    unique = {digest(frozen['baseline']): frozen['baseline']}
    unique.update({digest(r['state']): r['state'] for r in history})
    observations = {}
    for key, current in unique.items():
        scores = []
        for repeat in iteration_audit.REPEAT_IDS:
            summary = evaluated(audit, current, output / 'audit' / key[:16] / repeat,
                                repeat_id=repeat)
            metrics = selection_metrics(summary, config, audit)
            if not metrics['complete_coverage'] or any(r.get('error') for r in summary['results']):
                raise InfraError('Incomplete post-freeze audit; no partial mean')
            score_key = ('source_balanced_group_score' if (config.get('robust_gate') or {}).get(
                         'source_weights') else 'micro_task_score')
            if metrics[score_key] is None:
                raise InfraError('Post-freeze audit score unavailable')
            scores.append(metrics[score_key])
        observations[key] = {'score': sum(scores) / len(scores), 'seed_scores': scores}
    write_json(output / 'audit-observations.json', {
        'repeats': len(iteration_audit.REPEAT_IDS),
        'observations_by_state': observations,
        'baseline': observations[digest(frozen['baseline'])]['score'],
        'iterations': [{'iteration': r['iteration'],
                        'score': observations[digest(r['state'])]['score']}
                       for r in history],
        'note': 'Post-freeze observational data. Never used for decisions.'})
    write_json(output / 'status.json', {'status': 'iterations_complete',
                                        'iterations': len(history),
                                        'accepted': sum(r['accepted'] for r in history),
                                        'final_state': state})


def _run_term_boundary(output, iteration, term_len, history, harness_attempts,
                      recipe_history, policy_state, snapshot_state,
                      prev_term_gain, state, diagnosis, proposal_only=False, config=None):
    """Vertical + meta revision of the rules at a term boundary.

    Produces policy deltas, never system deltas. Retain/rollback a prior
    revision first, then snapshot the surviving policy, then apply vertical
    (per-operator) and meta (scheduler) revisions for the next term. Returns
    (policy_state, snapshot_state, prev_term_gain) so run() can thread the
    term-resume state back into its locals and the checkpoint.
    """
    original_policy = copy.deepcopy(policy_state.doc)
    if proposal_only:
        snapshot_state, prev_term_gain = None, None
    term_idx = (iteration + 1) // term_len - 1
    tdir = output / 'terms' / f'{term_idx:02d}'
    tdir.mkdir(parents=True, exist_ok=True)
    if proposal_only:
        # An interrupted proposal may be recomputed; discard its uncommitted outputs.
        for name in ('candidate-policy.json', 'candidate-policy-receipt.json', 'candidate-policy-rejected.json'):
            (tdir / name).unlink(missing_ok=True)
    term_iters = list(range(iteration + 1 - term_len, iteration + 1))
    term_hist = [history[i] for i in term_iters if 0 <= i < len(history)]
    current_gain = attribution.term_gain(term_hist)

    # 1. retain the previous revision's worth, if there was one
    if snapshot_state is not None:
        policy_state, decision = meta_scheduler.retain_or_rollback(
            policy_state, PolicyState(snapshot_state), current_gain,
            prev_term_gain, output_dir=tdir / 'retain.json')
        prev_term_gain = prev_term_gain if decision['decision'] == 'rollback' \
            else current_gain
    else:
        prev_term_gain = current_gain

    # 2. snapshot the SURVIVING policy (the basis the next term's retain
    #    compares against) BEFORE revising; a later rollback restores this.
    snapshot_state = copy.deepcopy(policy_state.doc)

    # 3. term summary under the surviving policy
    data_summaries = [h.get('validation') for h in term_hist
                      if h.get('operator') == 'data' and h.get('validation')]
    model_derivations = [h.get('derivation') for h in term_hist
                         if h.get('operator') in ('model', 'data')
                         and h.get('derivation')]
    ts = attribution.term_summary(
        term_idx, term_iters, term_hist, policy_state.version,
        total_cost=sum((h.get('cost_units') or 0) for h in term_hist),
        output_dir=tdir / 'term-summary.json')
    ts['data_validations'] = data_summaries
    ts['model_derivations'] = model_derivations

    # 4. vertical revisions: one per operator, from its own slice + waste.
    #    A vertical revision is a best-effort rule improvement; a model-side
    #    failure (structured generation, bad/claimed-old mismatch via
    #    RevisionError, or a transient service error) skips that operator's
    #    revision this term — the live policy stays — and never stops the loop.
    scheduler_only = assistance_protocol.scheduler_only(config or {})
    for target in (() if scheduler_only else ('model', 'harness', 'data')):
        view = attribution.operator_view(
            target, history, harness_attempts, data_summaries, model_derivations, diagnosis)
        try:
            new_state, rec = policy_revisor.revise(
                target, policy_state, view, model=state['model'],
                output_dir=tdir / f'vertical-{target}.json')
            if new_state is not None:
                policy_state = new_state
                suffix = 'proposed' if proposal_only else 'installed'
                write_json(tdir / f'vertical-{target}-{suffix}.json', rec)
            else:
                write_json(tdir / f'vertical-{target}-skipped.json', rec)
        except RevisionError as exc:
            write_json(tdir / f'vertical-{target}-rejected.json',
                       {'error': str(exc)})
        except (ValueError, RuntimeError) as exc:
            # StructuredGenerationError / service errors are model-side, not
            # loop-fatal: record and keep the live policy for this operator.
            write_json(tdir / f'vertical-{target}-skipped.json',
                       {'error': f'{type(exc).__name__}: {str(exc)[:300]}'})

    # 5. meta revision of the scheduler policy (same resilience contract).
    try:
        new_state, rec = meta_scheduler.revise(
            policy_state, ts, model=state['model'],
            output_dir=tdir / 'meta.json', **({'config': config} if scheduler_only else {}))
        if new_state is not None:
            policy_state = new_state
        else:
            write_json(tdir / 'meta-skipped.json', rec)
    except RevisionError as exc:
        write_json(tdir / 'meta-rejected.json', {'error': str(exc)})
    except (ValueError, RuntimeError) as exc:
        write_json(tdir / 'meta-skipped.json',
                   {'error': f'{type(exc).__name__}: {str(exc)[:300]}'})

    if proposal_only:
        from controller.rule_protocol import validate_candidate
        try:
            candidate_doc = validate_candidate(original_policy, policy_state.doc, config=config)
            write_json(tdir / 'candidate-policy.json', candidate_doc)
            write_json(tdir / 'candidate-policy-receipt.json', {
                'base_policy_digest': digest({k: v for k, v in original_policy.items() if k != 'version'}),
                'candidate_digest': digest(candidate_doc), 'production_installed': False})
        except (ValueError, RevisionError) as exc:
            write_json(tdir / 'candidate-policy-rejected.json', {'error': str(exc)})
        return PolicyState(original_policy), None, None

    write_json(output / 'term-state.json',
               {'term': term_idx, 'prev_term_gain': prev_term_gain,
                'snapshot_state': snapshot_state,
                'policy_version': policy_state.version})
    return policy_state, snapshot_state, prev_term_gain


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--output', required=True)
    args = ap.parse_args()
    from project_paths import output_path
    output = output_path(args.output, label='run output')
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(read_json(args.config), output)


if __name__ == '__main__':
    main()
