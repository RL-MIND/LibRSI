"""Bounded improve-only search. Local selection NEVER commits production state.

No model/runtime imports: the real adapter and deterministic tests use the same
engine. Completed stages are content-addressed; an interrupted expensive stage
is inconclusive and is not silently purchased again. Time/episode limits stop
dispatch of subsequent stages (not cancellation of an already running stage).
"""
import copy
import time
import threading
from pathlib import Path

from budgets import ceiling
from common import digest, file_sha256, paired_episode_seed, read_json, write_json
from controller.state_assets import fingerprint
from infra import InfraError, InspectionRequired


class NestedIntegrityError(InspectionRequired):
    pass


class NestedInterrupted(InspectionRequired):
    pass


class NoCandidate(RuntimeError):
    def __init__(self, summary):
        self.summary = summary
        super().__init__(summary['stop_reason'])


class CandidateRejected(ValueError):
    """A completed quality verdict, distinct from infrastructure failure."""
    def __init__(self, reason, info=None):
        self.info = info or {}
        super().__init__(reason)


class BudgetExhausted(Exception):
    pass


DEFAULTS = dict(max_candidates=2, max_seconds=3600, max_episodes=48,
                target_tasks=4, control_tasks=2, repeats=2)


def settings(config, operator):
    from token_policy import without_token_limits
    raw = without_token_limits(config.get('nested_rsi', {}).get(operator, {}))
    if set(raw) - set(DEFAULTS):
        raise ValueError('Unknown nested settings: ' + str(sorted(set(raw) - set(DEFAULTS))))
    result = {**DEFAULTS, **raw}
    for name, value in result.items():
        if value is None and name in ('max_seconds', 'max_episodes'):
            continue
        if type(value) is not int or value < 1:
            raise ValueError('Positive integer required for nested setting: ' + name)
    if result['repeats'] < 2 or result['max_candidates'] > 12:
        raise ValueError('Nested search requires >=2 repeats and <=12 candidates')
    minimum = 2 * result['repeats'] * (result['target_tasks'] + result['control_tasks'])
    if ceiling(result['max_episodes']) < minimum:
        raise ValueError('Nested episode budget must cover baseline and one full candidate')
    return result


def validate_config(config):
    from controller.candidate_batch import validate as validate_batches
    validate_batches(config)
    from controller.parallel_seeds import validate as validate_parallel
    validate_parallel(config)
    from controller.assistance_protocol import validate_config as validate_assistance
    validate_assistance(config)
    nested = config.get('nested_rsi', {})
    if not isinstance(nested, dict) or type(nested.get('enabled', False)) is not bool:
        raise ValueError('nested_rsi.enabled must be boolean')
    if set(nested) - {'enabled', 'harness', 'model'}:
        raise ValueError('Unknown nested_rsi fields')
    if nested.get('enabled'):
        for operator in ('harness', 'model'):
            settings(config, operator)
        if config.get('gate_confirmation_scope', 'full') != 'full':
            raise ValueError('Nested profile requires full outer confirmation')


def select_panel(rows, diagnosis, cfg):
    """Pin a small learning panel; controls have no observed failure in diagnosis.

    Controls are not asserted to be previously successful. Actual baseline
    executions establish which successes a candidate must retain.
    """
    if any(r.get('split_role') != 'improve' for r in rows):
        raise ValueError('Nested probes accept improve rows only')
    eligible = [r for r in rows if r.get('benchmark') not in ('acebench', 'xlam')]
    keys = [(r['domain'], str(r['task_id'])) for r in eligible]
    if len(keys) != len(set(keys)):
        raise ValueError('Duplicate nested panel task identity')
    failed = {(e['domain'], str(e['task_id'])) for e in diagnosis.get('evidence', [])
              if e.get('failure_labels') or e.get('benchmark_resolved') is False}
    targets = [r for r in eligible if (r['domain'], str(r['task_id'])) in failed]
    controls = [r for r in eligible if (r['domain'], str(r['task_id'])) not in failed]
    order = lambda r: (r['domain'], digest([r['domain'], str(r['task_id'])]))
    def balanced(items, count):
        # Round-robin domains so lexical ordering cannot crowd out telecom.
        groups = {d: sorted([r for r in items if r['domain'] == d], key=order)
                  for d in sorted({r['domain'] for r in items})}
        result = []
        while groups and len(result) < count:
            for domain in list(groups):
                result.append(groups[domain].pop(0))
                if not groups[domain]:
                    del groups[domain]
                if len(result) == count:
                    break
        return result
    targets = balanced(targets, cfg['target_tasks'])
    controls = balanced(controls, cfg['control_tasks'])
    return targets, controls


def local_verdict(baseline, candidate, target_count, width, mode='legacy'):
    """Screening predicate over paired episodes; NOT a significance test."""
    if len(baseline) != len(candidate) or not baseline:
        raise ValueError('Incomplete local paired outcomes')
    target_gains = target_regressions = control_regressions = gains = regressions = 0
    for i, (old, new) in enumerate(zip(baseline, candidate)):
        gain, regression = int(not old and new), int(old and not new)
        gains += gain
        regressions += regression
        if i % width < target_count:
            target_gains += gain
            target_regressions += regression
        else:
            control_regressions += regression
    if mode == 'net_gain':
        return dict(local_pass=gains > regressions, gains=gains, regressions=regressions,
                    net=gains-regressions, target_gains=target_gains,
                    target_regressions=target_regressions, control_regressions=control_regressions,
                    local_rule=mode, evidence_scope='improve-only; no regression veto')
    if mode != 'legacy':
        raise ValueError('Unknown local rule')
    return dict(local_pass=(target_gains > target_regressions and control_regressions == 0
                            and gains > regressions),
                gains=gains, regressions=regressions, net=gains-regressions,
                target_gains=target_gains, target_regressions=target_regressions,
                control_regressions=control_regressions,
                evidence_scope='adaptive improve-only screening; not held-out evidence')


def enforce_surface(operator, initial, candidate):
    allowed = {'harness'} if operator == 'harness' else {'model', 'adapter_path', 'recipe'}
    if set(initial) - set(candidate):
        raise NestedIntegrityError('Candidate removed state fields')
    changed = {k for k in set(initial) | set(candidate) if initial.get(k) != candidate.get(k)}
    if not changed or not changed <= allowed:
        raise NestedIntegrityError('Candidate changed protected surfaces: ' + str(changed))


class Journal:
    def __init__(self, root, request, cfg):
        self.lock = threading.RLock()
        self.active_stages = 0
        self.clock = time.monotonic()
        self.root = Path(root)
        self.cfg = cfg
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root / 'journal.json'
        signature = digest(request)
        if self.path.exists():
            self.doc = read_json(self.path)
            if self.doc['request_sha256'] != signature:
                raise NestedIntegrityError('Nested search inputs/assets changed')
        else:
            self.doc = dict(request_sha256=signature, request=request, stages={},
                            episodes=0, output_tokens=0, active_seconds=0.0)
            self.save()

    def save(self):
        with self.lock:
            write_json(self.path, self.doc)

    def charge_wall_time(self):
        now = time.monotonic()
        if self.active_stages:
            self.doc['active_seconds'] += now - self.clock
        self.clock = now

    def stage(self, name, request, function, episodes=0, retryable=False):
        key = digest(request)
        destination = self.root / name / 'stage-result.json'
        with self.lock:
            self.charge_wall_time()
            old = self.doc['stages'].get(name)
            if old:
                if old['request_sha256'] != key:
                    raise NestedIntegrityError('Changed nested stage: ' + name)
                if old['status'] == 'complete':
                    if not destination.is_file() or file_sha256(destination) != old['result_sha256']:
                        raise NestedIntegrityError('Changed nested stage result: ' + name)
                    return read_json(destination)
                if old['status'] == 'budget_exhausted':
                    raise BudgetExhausted(old.get('error', 'Previously exhausted stage'))
                if not retryable or old.get('inspection_required') or old.get('error_type') in ('NestedIntegrityError', 'InspectionRequired'):
                    raise NestedInterrupted('Unfinished non-replayable stage; inspect artifacts: ' + name)
                self.doc.setdefault('failed_attempts', []).append({'stage': name, **old})
            if (self.doc['episodes'] + episodes > ceiling(self.cfg['max_episodes'])
                    or self.doc['active_seconds'] >= ceiling(self.cfg['max_seconds'])):
                raise BudgetExhausted()
            self.doc['episodes'] += episodes
            self.doc['stages'][name] = dict(status='started', request_sha256=key,
                                           started_at=time.time(), reserved_episodes=episodes)
            self.active_stages += 1
            self.save()
        try:
            result = function()
        except BaseException as exc:
            with self.lock:
                self.charge_wall_time()
                self.active_stages -= 1
                self.doc['stages'][name].update(
                    status='budget_exhausted' if isinstance(exc, BudgetExhausted) else 'failed',
                    inspection_required=isinstance(exc, InspectionRequired),
                    error_type=type(exc).__name__, error=str(exc)[:800])
                self.save()
            raise
        with self.lock:
            self.charge_wall_time()
            self.active_stages -= 1
            self.doc['output_tokens'] += int(result.get('output_tokens', 0))
            write_json(destination, result)
            self.doc['stages'][name].update(status='complete', result_sha256=file_sha256(destination))
            self.save()
        return result


def run(operator, state, diagnosis, rows, config, output, propose, evaluate, feedback, ensure=None,
        release=None, context=None, first_local_pass=False):
    """Callbacks perform actual work; this engine owns budgets and local decisions.

    propose(local_state, diagnosis, trials, index, directory) -> (state, info)
    feedback(results, previous_diagnosis, directory) -> updated diagnosis
    evaluate(rows, state, config, directory) -> actual episode summary
    """
    if operator not in ('harness', 'model'):
        raise ValueError('Data uses its existing bounded preparation loop')
    cfg = settings(config, operator)
    initial = copy.deepcopy(state)
    assets = fingerprint(initial)
    targets, controls = select_panel(rows, diagnosis, cfg)
    panel = targets + controls
    journal = Journal(output, dict(operator=operator, state=initial, assets=assets,
                                   diagnosis=diagnosis, panel=panel, config=config, context=context,
                                   first_local_pass=first_local_pass), cfg)
    root = Path(output)
    trials, best, best_info, best_net = [], None, None, 0
    active_diagnosis = copy.deepcopy(diagnosis)
    stop = 'candidate_limit'

    def unchanged():
        if state != initial or fingerprint(initial) != assets:
            raise NestedIntegrityError('Inner search mutated production state/assets')

    def probe(current, name):
        if ensure:
            ensure(current)
        current_assets = fingerprint(current)
        flags, results, tokens = [], [], 0
        for repeat in range(cfg['repeats']):
            effective = {**config, '_attempt': f'nested-{digest(str(root.resolve()))[:12]}-{repeat}',
                         '_temperature': config['production_temperature']}
            request = dict(state=current, assets=current_assets, rows=panel, config=effective)
            def execute():
                result = evaluate(panel, current, effective, root / name / str(repeat))
                actual = result.get('results', [])
                if result.get('complete') is not True or len(actual) != len(panel):
                    raise InfraError('Incomplete nested probe')
                for row, outcome in zip(panel, actual):
                    if (outcome.get('domain'), str(outcome.get('task_id')), outcome.get('seed')) != (
                            row['domain'], str(row['task_id']), paired_episode_seed(row, effective)):
                        raise NestedIntegrityError('Nested task/seed pairing mismatch')
                    if outcome.get('error'):
                        raise InfraError('Nested execution error is not a quality verdict')
                    if type(outcome.get('resolved')) is not bool:
                        raise NestedIntegrityError('Missing boolean resolved verdict')
                return result
            result = journal.stage(f'{name}/{repeat}', request, execute, episodes=len(panel), retryable=True)
            flags.extend(r['resolved'] for r in result['results'])
            results.extend(result['results'])
            tokens += result.get('output_tokens', 0)
        if fingerprint(current) != current_assets:
            raise NestedIntegrityError('Candidate assets changed during probe')
        return flags, results, tokens

    try:
        if not targets or not controls:
            stop = 'insufficient_target_or_control_tasks'
        else:
            base_flags, _, _ = probe(initial, 'baseline')
            for index in range(cfg['max_candidates']):
                # Do not buy another training/proposal when its full probe cannot fit.
                # Existing stages are replayed before budget checks so resume is stable.
                if f'candidate-{index}/proposal' not in journal.doc['stages']:
                    if (journal.doc['episodes'] + len(panel) * cfg['repeats'] > ceiling(cfg['max_episodes'])
                            or journal.doc['active_seconds'] >= ceiling(cfg['max_seconds'])):
                        raise BudgetExhausted()
                parent = best if operator == 'harness' and best is not None and not first_local_pass else initial
                request = dict(parent=parent, diagnosis=active_diagnosis, trials=trials)
                def generate():
                    try:
                        candidate, info = propose(copy.deepcopy(parent), copy.deepcopy(active_diagnosis),
                                                  copy.deepcopy(trials), index, root / f'candidate-{index}')
                        enforce_surface(operator, initial, candidate)
                        return dict(candidate=candidate, info=info, assets=fingerprint(candidate),
                                    output_tokens=info.get('advice', {}).get('cost', {}).get('output_tokens', 0))
                    except CandidateRejected as exc:
                        return dict(rejected=True, reason=str(exc), info=exc.info,
                                    output_tokens=exc.info.get('advice', {}).get('cost', {}).get('output_tokens', 0))
                generated = journal.stage(f'candidate-{index}/proposal', request, generate)
                unchanged()
                if generated.get('rejected'):
                    trials.append(dict(index=index, info=generated['info'], rejected=True,
                                       reason=generated['reason']))
                    continue
                candidate, info = generated['candidate'], generated['info']
                if fingerprint(candidate) != generated['assets']:
                    raise NestedIntegrityError('Candidate changed after generation')
                flags, outcomes, _ = probe(candidate, f'candidate-{index}/probe')
                if release:
                    release(candidate)
                verdict = local_verdict(base_flags, flags, len(targets), len(panel))
                selected = verdict['local_pass'] and verdict['net'] > best_net
                trials.append(dict(index=index, info=info, candidate=candidate, local=verdict,
                                   selected_at_step=selected))
                if selected:
                    best, best_info, best_net = candidate, info, verdict['net']
                    if first_local_pass:
                        stop = 'first_local_pass'
                        break
                if index + 1 < cfg['max_candidates']:
                    # Recompute failure diagnosis from actual local execution, never selection.
                    active_diagnosis = journal.stage(
                        f'candidate-{index}/feedback', dict(outcomes=outcomes, previous=active_diagnosis),
                        lambda: feedback(outcomes, active_diagnosis, root / f'candidate-{index}/feedback'))
                unchanged()
    except BudgetExhausted:
        stop = 'dispatch_budget_exhausted'
    except BaseException as exc:
        write_json(root / 'status.json', dict(status='inconclusive', error_type=type(exc).__name__,
                                              error=str(exc), production_accepted=False))
        if isinstance(exc, Exception) and not isinstance(exc, InfraError):
            raise NestedInterrupted('Nested stage did not complete; inspect evidence: ' + str(exc)) from exc
        raise
    unchanged()
    summary = dict(schema_version=1, operator=operator, status='candidate_ready' if best else 'no_candidate',
                   stop_reason=stop, production_accepted=False, outer_verdict='pending' if best else 'not_run',
                   target_tasks=len(targets), control_tasks=len(controls), trials=trials,
                   selected_candidate=best, selected_info=best_info,
                   cost={k: journal.doc[k] for k in ('episodes', 'output_tokens', 'active_seconds')},
                   cost_scope='probe and Teacher completion tokens and stage wall time; Student proposal tokens not fully metered',
                   input_state_sha256=digest(initial), input_assets=assets)
    write_json(root / 'summary.json', summary)
    write_json(root / 'status.json', {'status': summary['status']})
    if best is None:
        raise NoCandidate(summary)
    return best, {**best_info, 'nested': summary}
