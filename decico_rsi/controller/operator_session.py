"""V2 improve-only sessions: fixed parent, disjoint transfer, durable dispatch.

Strategies own the intervention; this engine owns paired execution and the
single candidate boundary. A completed transfer check can never trigger repair.
"""
import copy
import time
from collections import Counter
from pathlib import Path

from budgets import ceiling
from common import digest, is_validation_group, paired_episode_seed, read_json, read_jsonl, write_json
from controller import assistance_protocol as assistance
from controller import nested_search as ns
from controller import call_meter
from controller.state_assets import fingerprint
from infra import InfraError


class SessionStopped(Exception):
    def __init__(self, reason, info=None):
        self.reason, self.info = reason, info or {}
        super().__init__(reason)


def group_key(row):
    return str(row.get('split_group') or row.get('group_id') or
               digest([row['domain'], str(row['task_id'])]))


def freeze_panels(rows, diagnosis, cfg, transfer_cfg, *, allow_partial_targets=True,
                  role_registry=None, session_id=None):
    """Select representatives before outcomes; never split a task group."""
    if role_registry is not None:
        from controller.panel_registry import allocate
        return allocate(rows,diagnosis,cfg,transfer_cfg,role_registry,session_id)
    unique = {}
    failed = {(r.get('domain'), str(r.get('task_id'))) for r in diagnosis.get('evidence', [])
              if r.get('failure_labels') or r.get('benchmark_resolved') is False}
    for row in rows:
        if row.get('split_role') != 'improve':
            raise ValueError('V2 panels accept improve rows only')
        key = group_key(row)
        if key not in unique or ((row['domain'], str(row['task_id'])) in failed and
                                 (unique[key]['domain'], str(unique[key]['task_id'])) not in failed):
            unique[key] = row
    eligible = list(unique.values())
    # Ask for enough targets/controls at once so role allocation cannot overlap.
    expanded = {**cfg,
                'target_tasks': cfg['target_tasks'] + transfer_cfg['transfer_target_tasks'],
                'control_tasks': cfg['control_tasks'] + transfer_cfg['transfer_control_tasks']}
    targets, controls = ns.select_panel(eligible, diagnosis, expanded)
    target_count = cfg['target_tasks']
    if allow_partial_targets and 0 < len(targets) < expanded['target_tasks']:
        # Keep a development target, then reserve as many independent transfer
        # targets as possible. Controls never substitute for diagnosed targets.
        reserved = min(transfer_cfg['transfer_target_tasks'], len(targets) - 1)
        target_count = len(targets) - reserved
    elif len(targets) != expanded['target_tasks']:
        raise SessionStopped('insufficient_evidence', {'required': expanded,
                              'available_targets': len(targets), 'available_controls': len(controls)})
    if len(controls) != expanded['control_tasks']:
        raise SessionStopped('insufficient_evidence', {'required': expanded,
                              'available_targets': len(targets), 'available_controls': len(controls)})
    return (targets[:target_count], controls[:cfg['control_tasks']],
            targets[target_count:], controls[cfg['control_tasks']:])


def transfer_verdict(baseline, candidate, target_count, width, mode='legacy'):
    result = ns.local_verdict(baseline, candidate, target_count, width)
    result['local_pass'] = (True if mode == 'net_gain' else result['net'] >= 0 and result['control_regressions'] == 0)
    result['observational_only'] = mode == 'net_gain'
    result['evidence_scope'] = 'session-reserved improve screening; not independent test'
    return result


def rejection_breakdown(trials, transfer=None, stop=None):
    """Descriptive failure stages; never reinterpret them as measured rewards."""
    causes = Counter()
    for trial in trials:
        if trial.get('rejected'):
            causes[trial.get('reason', 'proposal_rejected')] += 1
        elif trial.get('local', {}).get('local_pass') is False:
            local = trial['local']
            if local.get('control_regressions', 0):
                causes['local_control_regression'] += 1
            if local.get('target_gains', 0) <= local.get('target_regressions', 0):
                causes['local_no_target_gain'] += 1
    if transfer is not None and not transfer['local_pass']:
        causes['transfer_rejected'] += 1
    if stop not in (None, 'candidate_limit', 'candidate_ready', 'transfer_rejected'):
        causes[stop] += 1
    return dict(causes)


def proposal_diagnosis(diagnosis, panel):
    """Rebuild a view, rather than retaining aggregate text about reserved tasks."""
    allowed = {(r['domain'], str(r['task_id'])) for r in panel}
    permitted = lambda r: (r.get('domain'), str(r.get('task_id'))) in allowed
    evidence = [copy.deepcopy(r) for r in diagnosis.get('evidence', []) if permitted(r)]
    cases = [copy.deepcopy(r) for r in diagnosis.get('diagnosis_cases', []) if permitted(r)]
    refs = {r['case_ref'] for r in cases if r.get('case_ref')}
    remedies = [copy.deepcopy(r) for r in diagnosis.get('remedies', [])
                if r.get('evidence_refs') and set(r['evidence_refs']) <= refs]
    counts = dict(Counter(label for r in evidence for label in r.get('failure_labels', [])))
    return {'counts': counts, 'evidence': evidence, 'diagnosis_cases': cases,
            'remedies': remedies, 'summary': 'Observed development-panel counts: ' + str(counts),
            'scope': 'current development panel only; session transfer evidence excluded'}


def _tokens(value):
    """Legacy callback fallback; real client calls have their own durable ledger."""
    if not isinstance(value, dict):
        return 0
    if 'output_tokens' in value:
        return int(value.get('output_tokens') or 0)
    records = value.get('records', value.get('llm_records', []))
    total = sum(int((r.get('usage') or {}).get('completion_tokens') or 0) for r in records)
    advice = value.get('advice', {})
    return total + int(advice.get('cost', {}).get('output_tokens', 0))


def decision_state_summary(state, assets):
    """Pure audit summary; these fields are not contextual posterior features."""
    return {'model': state['model'], 'data_version': state.get('data_version', 0),
            'state_sha256': digest(state), 'assets_sha256': digest(assets),
            'harness_sha256': digest(assets['harness']),
            'adapter_sha256': digest(assets['adapter']) if assets.get('adapter') is not None else None,
            'accepted_pool_sha256': assets.get('accepted_pool'),
            'accepted_snapshot_sha256': assets.get('accepted_snapshot'),
            'recipe_sha256': digest(state.get('recipe')),
            'use': 'audit_only; hashes are never numerical capability features'}


def source_learning_context(state, config, session, trials, index, iteration):
    """Observed pre-decision features; absent measurements stay explicitly missing."""
    runtime = config.get('_bayesian_runtime_context') or {}
    features = {k: runtime.get(k) for k in ('model_generation', 'harness_generation')}
    features.update(outer_iteration=iteration, data_version=state.get('data_version'),
                    attempt_index=index, student_attempts=0, teacher_attempts=0,
                    temporary_harness_attempts=0, student_success_rate=None,
                    control_success_rate=None, previous_local_gain=None,
                    previous_control_regression_rate=None, previous_training_healthy=None,
                    remaining_budget_fraction=None)
    # Full improve aggregates may include this session's reserved transfer tasks.
    # H/M use only the completed development baseline, never that aggregate.
    features.update(getattr(session, 'baseline_learning_context', {}) or {})
    panel = getattr(session, 'panel', [])
    domains = {r['domain'] for r in panel}
    features['domain'] = next(iter(domains)) if len(domains) == 1 else 'mixed' if domains else 'unknown'
    for trial in trials:
        source = (trial.get('info') or {}).get('proposal_source', '')
        features['student_attempts'] += int(source.startswith('student'))
        features['teacher_attempts'] += int(source.startswith('teacher'))
    samples = read_jsonl(state['data_path']) if state.get('data_path') else []
    groups_known = all(isinstance(s.get('split_group'), str) and s['split_group'] for s in samples)
    groups = {s['split_group'] for s in samples} if groups_known else None
    features.update(
        data_train_groups=sum(not is_validation_group(g) for g in groups) if groups is not None else None,
        data_validation_groups=sum(is_validation_group(g) for g in groups) if groups is not None else None,
        data_domain_count=len({s.get('task', {}).get('domain') for s in samples
                               if s.get('task', {}).get('domain')}),
        data_failure_type_count=len({f for s in samples for f in s.get('failure_labels', [])}))
    cfg = getattr(session, 'cfg', {})
    limit = cfg.get('max_candidates')
    if isinstance(limit, int) and limit > 0:
        features['remaining_budget_fraction'] = max(0, limit - index) / limit
    if trials:
        previous, info = trials[-1], trials[-1].get('info') or {}
        local = previous.get('local')
        if previous.get('complete') is True and local is not None:
            pairs = len(panel) * cfg.get('repeats', 0)
            controls = len(getattr(session, 'controls', [])) * cfg.get('repeats', 0)
            net = local.get('net')
            if net is not None and pairs:
                features['previous_local_gain'] = net / pairs
            if local.get('control_regressions') is not None and controls:
                features['previous_control_regression_rate'] = local['control_regressions'] / controls
        if info.get('failure_kind') == 'training_health_rejected':
            features['previous_training_healthy'] = False
        elif info.get('health') and previous.get('candidate'):
            features['previous_training_healthy'] = True
    return features


def baseline_learning_context(session, flags):
    width, repeats = len(session.panel), session.cfg['repeats']
    if not width or len(flags) != width * repeats or any(type(v) is not bool for v in flags):
        raise ns.NestedIntegrityError('Capability features require a complete development baseline')
    targets = [v for i, v in enumerate(flags) if i % width < len(session.targets)]
    controls = [v for i, v in enumerate(flags) if i % width >= len(session.targets)]
    return {'student_success_rate': sum(targets) / len(targets) if targets else None,
            'control_success_rate': sum(controls) / len(controls) if controls else None}


def paired_local_measurement(session, baseline, candidate, outcomes):
    """Reproducible development pairs, never transfer or held-out outcomes."""
    width, repeats = len(session.panel), session.cfg['repeats']
    if not width or any(len(values) != width * repeats for values in (baseline, candidate, outcomes)):
        raise ns.NestedIntegrityError('Local measurement requires every declared paired outcome')
    pairs = []
    for i, (old, new, outcome) in enumerate(zip(baseline, candidate, outcomes)):
        row, repeat = session.panel[i % width], i // width
        expected_seed = paired_episode_seed(row, {**session.config,
            '_attempt': f'v2-{session.seed_namespace}-{repeat}',
            '_temperature': session.config['production_temperature']})
        if (row.get('split_role') != 'improve' or type(old) is not bool or type(new) is not bool or
                (outcome.get('domain'), str(outcome.get('task_id')), outcome.get('seed')) !=
                (row['domain'], str(row['task_id']), expected_seed)):
            raise ns.NestedIntegrityError('Local measurement task, seed or scope mismatch')
        pairs.append({'domain': row['domain'], 'task_id': str(row['task_id']),
                      'split_group': group_key(row), 'split_role': 'improve',
                      'panel_role': 'target' if i % width < len(session.targets) else 'control',
                      'repeat': repeat, 'seed': expected_seed,
                      'baseline_resolved': old, 'candidate_resolved': new})
    return {'scope': 'development_improve_only', 'local_rule': session.local_rule, 'target_count': len(session.targets),
            'panel_width': width, 'repeats': repeats, 'pairs': pairs,
            'independent_bernoulli_observations': 1}


def _local_measurement(strategy, trial, outcome, reason):
    info = trial.get('info') or {}
    decision = info['bayes_decision']
    operator = decision['node'].split('.', 1)[0]
    local = trial.get('local')
    # Whitelists deliberately exclude transfer, outer gates and arbitrary LLM text.
    verdict = ({k: copy.deepcopy(local[k]) for k in ('local_pass', 'gains', 'regressions', 'net',
                'target_gains', 'target_regressions', 'control_regressions', 'changed_domain_guard') if k in local}
               if local is not None else None)
    training = {k: copy.deepcopy(info[k]) for k in ('health', 'train_samples', 'val_samples',
                'dropped', 'train_steps', 'sample_diagnostics', 'observed_metrics',
                'training_request_sha256', 'training_result_sha256') if k in info}
    return {'schema_version': 1, 'decision_family': operator + '_assistance',
            'candidate_index': trial['index'], 'proposal_source': info.get('proposal_source'),
            'scope': 'candidate_local_only', 'success': outcome, 'reason': reason,
            'failure_kind': info.get('failure_kind'),
            'local_evaluation_complete': local is not None,
            'local_verdict': verdict, 'paired_evidence': copy.deepcopy(trial.get('local_measurement')),
            'training': training, 'bernoulli_observations': 1,
            'formal_feedback_used': False}


def observe_candidate(config, strategy, trial):
    """Observe each selected author once, including final/cached terminal paths.

    This is a local label. A later transfer/outer rejection cannot change it.
    Service interruption and budget exhaustion supply no Bernoulli outcome.
    """
    info = trial.get('info') or {}
    decision = info.get('bayes_decision')
    if not decision:
        return
    from controller import decision_router
    if decision_router.tree_enabled(config) and (trial.get('censored') or trial.get('complete') is False):
        outcome, reason = None, trial.get('reason') or 'incomplete_candidate_evaluation'
    elif trial.get('local') is not None:
        outcome = bool(trial['local']['local_pass'])
        reason = 'local_pass' if outcome else 'local_rejected'
    elif (info.get('failure_kind') in ('proposal_invalid', 'training_health_rejected', 'needs_data') or
          trial.get('reason') in ('proposal_invalid', 'invalid_advice', 'no_supported_recipe', 'needs_data')):
        outcome, reason = False, trial.get('reason') or info.get('failure_kind')
    else:
        outcome, reason = None, trial.get('reason') or 'inconclusive'
    if decision_router.tree_enabled(config) and outcome is not None:
        strategy.pending_observation = None
        # Only terminal candidate evidence owns this immutable measurement key.
        # A censored probe may resume and later produce its first local verdict.
        decision_router.record_measurement(config, strategy.run_root, decision, 'local',
                                          _local_measurement(strategy, trial, outcome, reason))
    decision_router.observe(config, strategy.run_root, decision, outcome,
        reason=reason, evidence={'candidate_index': trial['index'],
                                 'proposal_source': info.get('proposal_source')})
    if decision_router.contextual_enabled(config) and outcome is False:
        record_terminal_zero(config, strategy, decision, trial['index'], reason)
    if decision_router.tree_enabled(config):
        strategy.pending_observation = None


def record_terminal_zero(config, strategy, decision, index, reason):
    """A discarded candidate's realized adoption gain is zero, not a measured gate delta."""
    from controller import decision_router
    evidence = {'scope': 'candidate_terminal', 'candidate_index': index, 'reason': reason,
                'accepted': False, 'gate_evaluated': False, 'formal_delta': None,
                'interpretation': 'realized formal gain of this discarded candidate; not a counterfactual effect'}
    decision_router.record_measurement(config, strategy.run_root, decision, 'formal',
                                      {**evidence, 'realized_formal_gain': 0.0})
    decision_router.record_reward(config, strategy.run_root, decision, 'candidate-terminal', 0.0,
                                  evidence=evidence)


class Session:
    def __init__(self, operator, state, diagnosis, rows, config, output, evaluate,
                 ensure=None, release=None, context=None):
        self.operator, self.config = operator, config
        self.local_rule = config.get('harness_search', {}).get('local_rule', 'legacy')
        self.meter = call_meter._active
        self.cfg = ns.settings(config, operator)
        self.policy = assistance.settings(config)
        self.cfg['max_seconds'] = min(ceiling(self.cfg['max_seconds']),
                                     self.policy['session_budget']['max_wall_seconds'])
        self.initial = copy.deepcopy(state)
        self.original = state
        self.assets = fingerprint(state)
        self.root = Path(output)
        self.evaluate, self.ensure, self.release = evaluate, ensure, release
        self.trials, self.active_diagnosis = [], copy.deepcopy(diagnosis)
        self.targets, self.controls, self.transfer_targets, self.transfer_controls = freeze_panels(
            rows, diagnosis, self.cfg, self.policy[operator], allow_partial_targets=True,
            role_registry=(context or {}).get('panel_role_root'), session_id=str(Path(output).resolve()))
        self.panel = self.targets + self.controls
        self.transfer_panel = self.transfer_targets + self.transfer_controls
        self.active_diagnosis = proposal_diagnosis(diagnosis, self.panel)
        # Same seeds across A/B/C and trial old/new, independent of output path.
        self.seed_namespace = digest({'state_assets': self.assets, 'seed': config['seed'],
                                      'panel': self.panel, 'transfer': self.transfer_panel})[:16]
        self.journal = ns.Journal(self.root, {
            'protocol_version': self.policy['protocol_version'], 'operator': operator, 'state': self.initial,
            'assets': self.assets, 'diagnosis': diagnosis, 'panel': self.panel,
            'transfer': self.transfer_panel, 'config': config, 'context': context}, self.cfg)
        self.transfer_done = False
        write_json(self.root / 'panel-manifest.json', {
            'targets': self.targets, 'controls': self.controls,
            'transfer_targets': self.transfer_targets, 'transfer_controls': self.transfer_controls,
            'requested_sizes': {'targets': self.cfg['target_tasks'], 'controls': self.cfg['control_tasks'],
                                'transfer_targets': self.policy[operator]['transfer_target_tasks'],
                                'transfer_controls': self.policy[operator]['transfer_control_tasks']},
            'actual_sizes': {'targets': len(self.targets), 'controls': len(self.controls),
                             'transfer_targets': len(self.transfer_targets),
                             'transfer_controls': len(self.transfer_controls)},
            'seed_namespace': self.seed_namespace, 'repeats': self.cfg['repeats'],
            'transfer_feedback_allowed': False})

    def unchanged(self):
        if self.original != self.initial or fingerprint(self.initial) != self.assets:
            raise ns.NestedIntegrityError('V2 session mutated formal state/assets')

    def check_budget(self, episodes=0):
        from controller.candidate_batch import limit
        reserve = 0 if self.transfer_done else limit(self.config, self.operator) * 2 * len(self.transfer_panel) * self.cfg['repeats']
        doc = self.journal.doc
        if (doc['episodes'] + episodes + reserve > ceiling(self.cfg['max_episodes']) or
                doc['active_seconds'] >= self.cfg['max_seconds']):
            raise ns.BudgetExhausted()

    def probe(self, current, name, rows=None):
        with self.meter.phase('transfer' if name.startswith('transfer-check/') else 'execution'):
            return self._probe(current, name, rows)

    def _probe(self, current, name, rows=None):
        rows = self.panel if rows is None else rows
        if not rows or any(row.get('split_role') != 'improve' for row in rows):
            raise ns.NestedIntegrityError('V2 probe requires nonempty improve panel')
        if self.ensure:
            self.ensure(current)
        assets = fingerprint(current)
        flags, outcomes, tokens = [], [], 0
        try:
            def measure(repeat):
                cfg = {**self.config, '_attempt': f'v2-{self.seed_namespace}-{repeat}',
                       '_temperature': self.config['production_temperature']}
                request = {'state': current, 'assets': assets, 'rows': rows, 'config': cfg}
                def execute():
                    result = self.evaluate(rows, current, cfg, self.root / name / str(repeat))
                    actual = result.get('results', [])
                    if result.get('complete') is not True or len(actual) != len(rows):
                        raise InfraError('Incomplete V2 paired probe')
                    for row, outcome in zip(rows, actual):
                        if (outcome.get('domain'), str(outcome.get('task_id')), outcome.get('seed')) != (
                                row['domain'], str(row['task_id']), paired_episode_seed(row, cfg)):
                            raise ns.NestedIntegrityError('V2 task/seed pairing mismatch')
                        if outcome.get('error'):
                            raise InfraError('V2 execution error is not a quality rejection')
                        if type(outcome.get('resolved')) is not bool:
                            raise ns.NestedIntegrityError('Missing boolean V2 result')
                    return result
                result = self.journal.stage(f'{name}/{repeat}', request, execute, episodes=len(rows), retryable=True)
                return result
            from controller.parallel_seeds import seed_pool
            with seed_pool(self.config, self.root / name / 'parallel-seeds', self.cfg['repeats']) as mapped:
                repeated = mapped(measure, range(self.cfg['repeats']))
            for result in repeated:
                flags.extend(row['resolved'] for row in result['results'])
                outcomes.extend(result['results'])
                tokens += int(result.get('output_tokens') or 0)
            if fingerprint(current) != assets:
                raise ns.NestedIntegrityError('Candidate assets changed during V2 probe')
            return flags, outcomes, tokens
        finally:
            if self.release and current != self.initial:
                self.release(current)
            if self.ensure:
                self.ensure(self.initial)


def run(operator, state, diagnosis, rows, config, output, strategy, evaluate, feedback,
        ensure=None, release=None, context=None):
    meter = call_meter.CallMeter(Path(output) / 'calls.json', assistance.settings(config)['session_budget'])
    with call_meter.activate(meter):
        return _run(operator, state, diagnosis, rows, config, output, strategy, evaluate,
                    feedback, ensure, release, context)


def _run(operator, state, diagnosis, rows, config, output, strategy, evaluate, feedback,
         ensure=None, release=None, context=None):
    session, best, best_info, transfer = None, None, None, None
    from controller import candidate_batch as batches
    batch_mode = batches.enabled(config, operator)
    rank_candidates = batch_mode or (operator == 'harness' and config.get('harness_search', {}).get('selection') == 'best_local')
    promoted = []
    stop, stop_info = 'candidate_limit', {}
    root = Path(output)
    from controller import decision_router
    tree = decision_router.tree_enabled(config)
    if tree:
        strategy.pending_observation = None
    try:
        session = Session(operator, state, diagnosis, rows, config, output,
                          evaluate, ensure, release, context)
        s = session
        if batch_mode and decision_router.contextual_enabled(config):
            snapshot_path = root / 'posterior-snapshot.json'
            db = decision_router.store(config, strategy.run_root)
            if snapshot_path.exists():
                saved = read_json(snapshot_path)
                if saved['sha256'] != digest(saved['value']):
                    raise ns.NestedIntegrityError('Frozen posterior snapshot changed')
                snapshot = saved['value']
            else:
                snapshot = db.freeze_reward_records()
                batches.freeze(snapshot_path, snapshot)
            if snapshot['namespace_sha256'] != digest(db.namespace):
                raise ns.NestedIntegrityError('Frozen posterior namespace changed')
            strategy.posterior_snapshot = {'path': str(snapshot_path.resolve()),
                                           'sha256': digest(snapshot)}
        # No generation/training if the declared panel + reserved check cannot fit.
        if not s.journal.doc['stages']:
            s.check_budget(2 * len(s.panel) * s.cfg['repeats'])
        base_flags, _, _ = s.probe(s.initial, 'baseline')
        s.development_baseline_flags = list(base_flags)
        if decision_router.contextual_enabled(config):
            s.baseline_learning_context = baseline_learning_context(s, base_flags)
            write_json(root / 'baseline-capability.json', {
                'scope': 'development_improve_only', 'rates': s.baseline_learning_context,
                'target_pairs': len(s.targets) * s.cfg['repeats'],
                'control_pairs': len(s.controls) * s.cfg['repeats'],
                'independent_groups': len({group_key(row) for row in s.panel}),
                'flags': base_flags})
        if hasattr(strategy, 'prepare'):
            # Strategy initialization must run on replay; its expensive requests
            # have their own durable receipts. Charge actual preparation wall time.
            started = time.monotonic()
            try:
                with s.meter.phase('proposal'):
                    strategy.prepare(s)
            finally:
                s.journal.doc['active_seconds'] += time.monotonic() - started
                s.journal.save()
        for index in range(s.cfg['max_candidates']):
            name = f'candidate-{index}/proposal'
            if name not in s.journal.doc['stages']:
                required = (strategy.required_probe_episodes(s, index)
                            if hasattr(strategy, 'required_probe_episodes') else
                            len(s.panel) * s.cfg['repeats'])
                s.check_budget(required)
            request = {'parent': s.initial, 'diagnosis': s.active_diagnosis, 'trials': s.trials}
            def generate():
                try:
                    candidate, info = strategy.propose(copy.deepcopy(s.initial),
                        copy.deepcopy(s.active_diagnosis), copy.deepcopy(s.trials), index,
                        root / f'candidate-{index}')
                    ns.enforce_surface(operator, s.initial, candidate)
                    return {'candidate': candidate, 'info': info, 'assets': fingerprint(candidate),
                            'output_tokens': _tokens(info)}
                except ns.CandidateRejected as exc:
                    return {'rejected': True, 'reason': str(exc), 'info': exc.info,
                            'output_tokens': _tokens(exc.info)}
                except SessionStopped as exc:
                    pending_info = (getattr(strategy, 'pending_observation', None) or {}).get('info', {}) if tree else {}
                    return {'stopped': True, 'reason': exc.reason, 'info': {**pending_info, **exc.info},
                            'output_tokens': _tokens(exc.info)}
                except ns.BudgetExhausted:
                    pending_info = (getattr(strategy, 'pending_observation', None) or {}).get('info', {}) if tree else {}
                    return {'stopped': True, 'reason': 'budget_exhausted', 'info': pending_info}
            with s.meter.phase('proposal'):
                generated = s.journal.stage(name, request, generate)
            s.unchanged()
            if tree and generated.get('info', {}).get('bayes_decision'):
                strategy.pending_observation = {'index': index, 'info': generated['info']}
            if generated.get('stopped'):
                observe_candidate(config, strategy, {'index': index, 'info': generated['info'],
                    'reason': generated['reason'], 'stopped': True})
                raise SessionStopped(generated['reason'], generated['info'])
            if generated.get('rejected'):
                trial = {'index': index, 'info': generated['info'], 'rejected': True,
                         'reason': generated['reason'], 'complete': True}
                s.trials.append(trial)
                observe_candidate(config, strategy, trial)
                # Proposal/health rejection supplies its own structured feedback.
                continue
            candidate, info = generated['candidate'], generated['info']
            if fingerprint(candidate) != generated['assets']:
                raise ns.NestedIntegrityError('Candidate changed after generation')
            flags, outcomes, _ = s.probe(candidate, f'candidate-{index}/probe')
            verdict = ns.local_verdict(base_flags, flags, len(s.targets), len(s.panel), s.local_rule)
            if hasattr(strategy, 'check_candidate'):
                verdict = strategy.check_candidate(s, candidate, info, index, verdict, outcomes)
            trial = {'index': index, 'info': info, 'candidate': candidate,
                     'local': verdict, 'complete': True, 'selected_at_step': verdict['local_pass']}
            if tree:
                trial['local_measurement'] = paired_local_measurement(s, base_flags, flags, outcomes)
            s.trials.append(trial)
            observe_candidate(config, strategy, trial)
            if hasattr(strategy, 'retain_demonstrations'):
                strategy.retain_demonstrations(s, trial, outcomes)
            if verdict['local_pass'] and not rank_candidates:
                # These outcomes never enter diagnosis, strategy hooks, or a later proposal.
                s.transfer_done = True
                before, _, _ = s.probe(s.initial, 'transfer-check/baseline', s.transfer_panel)
                after, _, _ = s.probe(candidate, 'transfer-check/candidate', s.transfer_panel)
                transfer = transfer_verdict(before, after, len(s.transfer_targets), len(s.transfer_panel), s.local_rule)
                write_json(root / 'transfer-check/verdict.json', transfer)
                if transfer['local_pass']:
                    best, best_info, stop = candidate, info, 'candidate_ready'
                else:
                    stop = 'transfer_rejected'
                    if decision_router.contextual_enabled(config) and info.get('bayes_decision'):
                        record_terminal_zero(config, strategy, info['bayes_decision'], index, stop)
                break
            if index + 1 < s.cfg['max_candidates']:
                if s.policy['experiment_arm'] != 'A':
                    previous = copy.deepcopy(s.active_diagnosis)
                    with s.meter.phase('feedback'):
                        s.active_diagnosis = s.journal.stage(f'candidate-{index}/feedback',
                            {'outcomes': outcomes, 'previous': previous},
                            lambda: feedback(outcomes, previous, root / f'candidate-{index}/feedback'))
                if hasattr(strategy, 'after_trial'):
                    with s.meter.phase('feedback'):
                        strategy.after_trial(s, trial, outcomes)
            s.unchanged()
    except SessionStopped as exc:
        stop, stop_info = exc.reason, exc.info
    except ns.BudgetExhausted:
        stop = 'budget_exhausted'
        pending = getattr(strategy, 'pending_observation', None) if tree else None
        if pending:
            observe_candidate(config, strategy, {**pending, 'reason': stop, 'censored': True})
    except BaseException as exc:
        pending = getattr(strategy, 'pending_observation', None) if tree else None
        if pending:
            observe_candidate(config, strategy, {**pending, 'reason': 'execution_incomplete', 'censored': True})
        write_json(root / 'status.json', {'status': 'inconclusive', 'error_type': type(exc).__name__,
                                         'error': str(exc), 'production_accepted': False})
        if isinstance(exc, Exception) and not isinstance(exc, InfraError):
            raise ns.NestedInterrupted('V2 stage incomplete: ' + str(exc)) from exc
        raise
    finally:
        if ensure:
            ensure(state)
    if session and batch_mode:
        promoted = batches.finalists(session.trials, batches.limit(config, operator))
        batches.freeze(root / 'finalists.json', {
            'parent_state_sha256': digest(state), 'parent_assets': session.assets,
            'posterior_snapshot': getattr(strategy, 'posterior_snapshot', None),
            'candidates': promoted})
        if promoted:
            # Promotion is final before any reserved outcome is exposed.
            # All transfer results remain observational under this profile.
            session.transfer_done = True
            try:
                for finalist in promoted:
                    prefix = 'transfer-check/' + finalist['candidate_id']
                    before, _, _ = session.probe(session.initial, prefix + '/baseline', session.transfer_panel)
                    after, _, _ = session.probe(finalist['state'], prefix + '/candidate', session.transfer_panel)
                    verdict = transfer_verdict(before, after, len(session.transfer_targets),
                                               len(session.transfer_panel), session.local_rule)
                    finalist['transfer'] = verdict
                    write_json(root / prefix / 'verdict.json', verdict)
            except ns.BudgetExhausted as exc:
                # A partial finalist batch cannot silently become a smaller race.
                raise ns.NestedInterrupted('Finalist transfer observation incomplete; preserve batch') from exc
            best, best_info, stop = promoted[0]['state'], promoted[0]['info'], 'candidate_ready'
            transfer = promoted[0]['transfer']
    elif session and rank_candidates and best is None:
        eligible = [t for t in session.trials if t.get('local', {}).get('local_pass')]
        if eligible:
            try:
                chosen = max(eligible, key=lambda t: (t['local']['net'], -t['index']))
                best, best_info, stop = chosen['candidate'], chosen['info'], 'candidate_ready'
                session.transfer_done = True
                before, _, _ = session.probe(session.initial, 'transfer-check/baseline', session.transfer_panel)
                after, _, _ = session.probe(best, 'transfer-check/candidate', session.transfer_panel)
                transfer = transfer_verdict(before, after, len(session.transfer_targets), len(session.transfer_panel), 'net_gain')
                write_json(root / 'transfer-check/verdict.json', transfer)
            except ns.BudgetExhausted:
                best, best_info, stop = None, None, 'budget_exhausted'
            except BaseException as exc:
                write_json(root / 'status.json', {'status': 'inconclusive',
                    'error_type': type(exc).__name__, 'error': str(exc), 'production_accepted': False})
                if isinstance(exc, Exception) and not isinstance(exc, InfraError):
                    raise ns.NestedInterrupted('Reserved observation incomplete: ' + str(exc)) from exc
                raise
    if session:
        session.unchanged()
    cost = {k: session.journal.doc[k] if session else 0
            for k in ('episodes', 'output_tokens', 'active_seconds')}
    if session:
        metered = session.meter.totals()
        cost['api_calls'] = metered
        cost['prompt_tokens'] = metered['prompt_tokens']
        # Callback summaries overlap with API observations. Never sum both.
        cost['output_tokens'] = max(cost['output_tokens'], metered['completion_tokens'])
        cost['token_scope'] = 'Student/Teacher API ledger; runner summaries are overlapping, not additive'
    summary = {'schema_version': assistance.settings(config)['protocol_version'], 'operator': operator,
        'experiment_arm': assistance.settings(config)['experiment_arm'],
        'status': 'candidate_ready' if best else 'no_candidate',
        'stop_reason': stop, 'stop_info': stop_info, 'production_accepted': False,
        'outer_verdict': 'pending' if best else 'not_run',
        'trials': session.trials if session else [], 'selected_candidate': best,
        'selected_info': best_info, 'transfer': transfer, 'cost': cost,
        'target_tasks': len(session.targets) if session else 0,
        'control_tasks': len(session.controls) if session else 0,
        'transfer_target_tasks': len(session.transfer_targets) if session else 0,
        'transfer_control_tasks': len(session.transfer_controls) if session else 0,
        'input_state_sha256': digest(state), 'input_assets': fingerprint(state)}
    if batch_mode:
        summary['candidate_batch'] = {'version': 1, 'parent_state_sha256': digest(state),
            'posterior_snapshot': getattr(strategy, 'posterior_snapshot', None),
            'candidates': promoted, 'winner_id': None, 'status': 'ready' if promoted else 'no_candidate'}
    summary['rejection_breakdown'] = rejection_breakdown(summary['trials'], transfer, stop)
    if session and hasattr(strategy, 'finish'):
        strategy.finish(session, summary)
    write_json(root / 'summary.json', summary)
    write_json(root / 'status.json', {'status': summary['status']})
    if best is None:
        raise ns.NoCandidate(summary)
    return best, {**best_info, 'nested': summary,
                  **({'candidate_batch': summary['candidate_batch']} if batch_mode else {})}
