"""Bounded automatic rule evolution, with immutable evidence and atomic handoffs.

Production checkpoints are never rewritten by trials. A winning rule is installed
in a new production generation, retaining the production system (not a trial arm).
Every transition consumes at most one precommitted, disjoint meta shard.
"""
import copy
import fcntl
import math
import os
import shutil
from contextlib import contextmanager
from pathlib import Path
from project_paths import output_path

from common import digest, file_sha256, read_json, write_json
from controller import improver_trial as trial
from controller.rule_protocol import validate_candidate
from controller.state_assets import fingerprint
from controller.meta_shards import select, reservation_name
from learning.scope import load_partition


def validate_settings(settings):
    positive = ('cycles', 'production_rounds', 'trial_rounds', 'replicas',
                'wall_seconds_per_trial_arm', 'wall_seconds_per_production_segment',
                'meta_tasks_per_domain_per_cycle')
    keys = set(positive) | {'minimum_mean_advantage', 'require_nonnegative_each_replica',
                           'require_nonnegative_new_gain_each_replica'}
    if set(settings) != keys:
        raise ValueError('Unexpected recursive experiment settings')
    for key in positive:
        if type(settings[key]) is not int or settings[key] < 1:
            raise ValueError('Invalid recursive setting: ' + key)
    if settings['replicas'] < 2 or settings['replicas'] > 8 or settings['trial_rounds'] > 12:
        raise ValueError('Need 2..8 replicas and 1..12 trial rounds')
    threshold = settings['minimum_mean_advantage']
    if type(threshold) not in (int, float) or not math.isfinite(threshold) or not 0 < threshold <= 1:
        raise ValueError('Promotion requires a positive finite mean advantage')
    if any(settings[k] is not True for k in keys if k.startswith('require_')):
        raise ValueError('Per-replica nonregression requirements cannot be disabled')


def seal_plan(root, settings):
    root = output_path(root, label='recursive campaign')
    validate_settings(settings)
    config = read_json(root / 'config.json')
    from controller.assistance_protocol import validate_config
    validate_config(config, recursive=True)
    from controller.assistance_protocol import is_v2
    if is_v2(config):
        declared = config.get('recursive_settings')
        if declared != settings:
            raise ValueError('V2 C must seal recursive_settings in the experiment config')
    if ((root / 'run').exists() or (root / 'generations').exists()
            or any(k in config for k in ('bootstrap', 'evaluation_recovery', 'continuation_manifest'))
            or list(Path(config['data']).glob('meta-eval-use*.json'))):
        raise ValueError('Recursive plan requires a fresh, unused campaign')
    parts = load_partition(config)
    manifest = read_json(Path(config['data']) / 'manifest.json')
    if manifest.get('meta_reservation') != 'before_learning_from_official_train':
        raise ValueError('Meta data must be reserved before learning')
    if len(manifest.get('meta_shards', [])) != settings['cycles']:
        raise ValueError('Fresh meta shards must match the fixed cycle budget')
    for i in range(settings['cycles']):
        rows = select(parts['meta_eval'], manifest, i)
        if any(sum(r['domain'] == d for r in rows) != settings['meta_tasks_per_domain_per_cycle']
               for d in config['domains'] if d not in ('bfcl','acebench','xlam')):
            raise ValueError('Meta shard size disagrees with the fixed budget')
    plan = {'schema_version': 1, 'root': str(root), 'settings': settings,
            'config_sha256': file_sha256(root / 'config.json'),
            'runtime_sha256': digest(trial.runtime_hashes(root / 'runtime')),
            'manifest_sha256': file_sha256(Path(config['data']) / 'manifest.json'),
            'source_manifest_sha256': file_sha256(root / 'source-manifest.json')}
    write_json(root / 'recursive-plan.json', plan)
    return plan


def verify_root(root):
    plan = read_json(root / 'recursive-plan.json')
    validate_settings(plan['settings'])
    config = read_json(root / 'config.json')
    if (plan['root'] != str(root) or file_sha256(root / 'config.json') != plan['config_sha256']
            or digest(trial.runtime_hashes(root / 'runtime')) != plan['runtime_sha256']
            or file_sha256(Path(config['data']) / 'manifest.json') != plan['manifest_sha256']
            or file_sha256(root / 'source-manifest.json') != plan['source_manifest_sha256']):
        raise ValueError('Recursive plan inputs changed or campaign was moved')
    # The orchestrator and branch runtime must be exactly the prepared code.
    for path in trial.PROJECT.rglob('*.py'):
        relative = path.relative_to(trial.PROJECT)
        if 'tests' not in relative.parts and '__pycache__' not in relative.parts:
            if file_sha256(root / 'runtime' / relative) != file_sha256(path):
                raise ValueError('Recursive orchestrator runtime mismatch: ' + str(relative))
    load_partition(config)
    return plan, config


@contextmanager
def campaign_lock(root):
    """OS releases locks on exit; child process groups retain them while alive."""
    path = output_path(Path(root) / 'recursive.lock', label='recursive campaign lock')
    with path.open('a+') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError('Recursive campaign is already running') from exc
        old = os.environ.get('RSI_RECURSIVE_LOCK_FD')
        os.environ['RSI_RECURSIVE_LOCK_FD'] = str(handle.fileno())
        try:
            yield
        finally:
            if old is None:
                os.environ.pop('RSI_RECURSIVE_LOCK_FD', None)
            else:
                os.environ['RSI_RECURSIVE_LOCK_FD'] = old
            # Do not LOCK_UN: surviving children must retain the shared lock.


def completed_checkpoint(directory):
    cfg = read_json(directory / 'config.json')
    checkpoint = read_json(directory / 'run/controller-state.json')
    frozen = read_json(directory / 'run/frozen.json')
    from controller.assistance_protocol import is_v2
    if is_v2(cfg) and frozen.get('durable_state_sha256') != digest(trial.durable_hashes(directory / 'run')):
        raise ValueError('Frozen V2 consumed session budgets changed')
    if (read_json(directory / 'run/status.json')['status'] != 'pilot_iterations_complete'
            or checkpoint.get('pending_operator') is not None
            or len(checkpoint['history']) != cfg['iterations']
            or frozen['config'] != cfg or frozen['history'] != checkpoint['history']
            or frozen['final_state'] != checkpoint['state']
            or frozen['final_policy_state'] != checkpoint['policy_state']
            or read_json(directory / 'run/experiment.json')['config'] != cfg
            or frozen['state_assets'] != fingerprint(checkpoint['state'], checkpoint.get('training_pool'),
                                                      directory / 'run/synthetic/registry.jsonl')):
        raise ValueError('Production checkpoint is incomplete or changed')
    return checkpoint


def initial_state(root):
    """Seal/verify the real first-generation baseline for final paired reporting.

The initial state is reconstructed only from generation 000's completed frozen
baseline, never from a later generation's starting point or a supplied model id.
Both files can be safely completed after a crash between their atomic writes.
    """
    root = output_path(root, label='recursive initial state')
    directory = root / 'generations' / '000'
    completed_checkpoint(directory)
    frozen_path = directory / 'run/frozen.json'
    frozen = read_json(frozen_path)
    baseline = read_json(directory / 'run/baseline.json')
    state = frozen['baseline']
    assets = fingerprint(state)
    if (baseline['state'] != state or baseline.get('state_assets') != assets
            or frozen.get('baseline_assets') != assets):
        raise ValueError('Recursive initial baseline assets or identity changed')
    receipt = {'schema_version': 1, 'source_generation': str(directory),
               'source_frozen_sha256': file_sha256(frozen_path),
               'state_sha256': digest(state), 'state_assets': assets}
    state_path, receipt_path = root / 'initial-state.json', root / 'initial-state-receipt.json'
    if state_path.exists() and read_json(state_path) != state:
        raise ValueError('Recursive initial state differs from generation 000 baseline')
    if receipt_path.exists() and read_json(receipt_path) != receipt:
        raise ValueError('Recursive initial state receipt changed')
    if not state_path.exists():
        write_json(state_path, state)
    if not receipt_path.exists():
        write_json(receipt_path, receipt)
    return copy.deepcopy(state)


def prepare_generation(root, index, config, settings, previous=None, policy=None):
    directory = root / 'generations' / f'{index:03d}'
    cfg = copy.deepcopy(config)
    cfg.update(iterations=(index + 1) * settings['production_rounds'],
               term_iterations=settings['production_rounds'], experiment_mode='pilot',
               rule_revision_mode='propose_only' if index < settings['cycles'] else 'frozen',
               rule_propose_at_end=index < settings['cycles'])
    from controller.assistance_protocol import is_v2
    v2 = is_v2(cfg)
    if v2:
        cfg['operator_assistance']['execution_role'] = ('production' if index < settings['cycles']
                                                        else 'production_final')
        cfg['model_training_seed'] = config.get('model_training_seed', config['seed'])
    contract = {'index': index, 'config': cfg,
                'parent_frozen_sha256': file_sha256(previous / 'run/frozen.json') if previous else None,
                'policy_sha256': digest(policy) if policy is not None else None}
    marker = directory / 'generation.json'
    if marker.exists():
        record = read_json(marker)
        if record['contract'] != contract or read_json(directory / 'config.json') != cfg:
            raise ValueError('Prepared production generation contract changed')
        if digest(trial.runtime_hashes(directory / 'runtime')) != digest(trial.runtime_hashes(root / 'runtime')):
            raise ValueError('Production runtime changed')
        if record['initial_checkpoint_sha256'] is not None:
            if file_sha256(directory / 'initial-checkpoint.json') != record['initial_checkpoint_sha256']:
                raise ValueError('Installation receipt changed')
            initial = read_json(directory / 'initial-checkpoint.json')
            live = read_json(directory / 'run/controller-state.json')
            if initial['policy_state'] != policy or live['policy_state'] != policy:
                raise ValueError('Installed policy changed before production resume')
            if not (directory / 'run/experiment.json').exists() and live != initial:
                raise ValueError('Unstarted production checkpoint changed')
            if digest(trial.tree_hashes(directory / 'run/inputs')) != record['inputs_sha256']:
                raise ValueError('Installed input assets changed')
            if not (directory / 'run/experiment.json').exists() and digest(
                    trial.durable_hashes(directory / 'run')) != record.get('durable_sha256'):
                raise ValueError('Installed consumed V2 budgets changed before production')
        return directory
    if directory.exists():
        # No generation marker means no execution was authorized. Only remove
        # our incomplete preparation; never erase an executed directory.
        if (directory / 'run/experiment.json').exists() or list(directory.glob('process*.log')):
            raise ValueError('Uncommitted generation contains execution evidence')
        shutil.rmtree(directory)
    directory.mkdir(parents=True)
    trial.copy_tree(root / 'runtime', directory / 'runtime')
    shutil.copy2(root / 'source-manifest.json', directory / 'source-manifest.json')
    if previous:
        checkpoint = completed_checkpoint(previous)
        old = checkpoint['policy_state']
        if policy != old:
            policy = validate_candidate(old, policy, cfg)
        clone = trial.clone_checkpoint(checkpoint, directory / 'run', policy,
                                       source_run=previous / 'run', isolate_service=v2)
        write_json(directory / 'initial-checkpoint.json', clone)
        registry = previous / 'run/synthetic/registry.jsonl'
        if registry.exists():
            target = directory / 'run/synthetic/registry.jsonl'
            target.parent.mkdir(parents=True)
            shutil.copy2(registry, target)
        if fingerprint(clone['state'], clone.get('training_pool'), directory / 'run/synthetic/registry.jsonl') != fingerprint(
                checkpoint['state'], checkpoint.get('training_pool'), registry):
            raise ValueError('Installing policy changed production assets')
    write_json(directory / 'config.json', cfg)
    write_json(marker, {'contract': contract, 'initial_checkpoint_sha256':
                       file_sha256(directory / 'initial-checkpoint.json') if previous else None,
                       'inputs_sha256': digest(trial.tree_hashes(directory / 'run/inputs')) if previous else None,
                       'durable_sha256': digest(trial.durable_hashes(directory / 'run')) if previous else None})
    return directory


def promotion_verdict(result, request, settings):
    """Recompute from bounded per-repeat scores, never trust a recommendation label."""
    from benchmarks.robust_gate import repeat_count
    repeats = repeat_count(request, 'evaluation_repeats')
    replicas = result.get('replicas', [])
    if len(replicas) != settings['replicas'] or len(replicas) != len(request['seeds']):
        raise ValueError('Incomplete replica coverage')
    differences, new_gains = [], []
    for replica, seed in zip(replicas, request['seeds']):
        measurements = replica.get('measurements', [])
        if replica['seed'] != seed or len(measurements) != repeats:
            raise ValueError('Evaluation seed or repeat coverage mismatch')
        for scores in measurements:
            if set(scores) != {'initial', 'old', 'new'} or any(
                    type(v) not in (float, int) or not math.isfinite(v) or not 0 <= v <= 1
                    for v in scores.values()):
                raise ValueError('Invalid evaluation scores')
        means = {a: sum(m[a] for m in measurements) / repeats for a in ('initial', 'old', 'new')}
        difference, new_gain = means['new'] - means['old'], means['new'] - means['initial']
        if (replica['means'] != means or replica['difference'] != difference
                or replica['new_gain'] != new_gain or replica['old_gain'] != means['old'] - means['initial']):
            raise ValueError('Trial summary contradicts measurements')
        differences.append(difference)
        new_gains.append(new_gain)
    effect = sum(differences) / len(differences)
    if result['mean_gain_difference'] != effect:
        raise ValueError('Mean effect contradicts measurements')
    promote = (effect >= settings['minimum_mean_advantage']
               and all(d >= 0 for d in differences) and all(g >= 0 for g in new_gains))
    return {'promote': promote, 'mean_advantage': effect,
            'replica_advantages': differences, 'replica_new_gains': new_gains,
            'reason': 'fixed_promotion_gate_passed' if promote else 'fixed_promotion_gate_failed'}



def full_verdict(trial_root, settings, config):
    result = read_json(trial_root / 'result.json')
    request = read_json(trial_root / 'request.json')
    verdict = promotion_verdict(result, request, settings)
    if config.get('robust_gate'):
        from benchmarks.meta import judge
        robust = judge(result['replicas'], result['meta_rows'], config, request['seeds'])
        verdict['robust'] = robust
        from controller.assistance_protocol import is_v2
        if robust.get('decision_mode') == 'weighted_mean' and not is_v2(config):
            # The user-selected mean-only protocol uses one acceptance metric.
            # Per-replica and per-source differences remain diagnostic evidence.
            verdict['promote'] = robust['accepted']
            verdict['acceptance_rule'] = robust['acceptance_rule']
        else:
            verdict['promote'] = verdict['promote'] and robust['accepted']
        verdict['reason'] = 'fixed_promotion_gate_passed' if verdict['promote'] else 'fixed_promotion_gate_failed'
    return verdict


def choose_policy(root, index, directory, settings, trial_execute):
    checkpoint = completed_checkpoint(directory)
    old = checkpoint['policy_state']
    config = read_json(directory / 'config.json')
    target = root / 'decisions' / f'{index:03d}.json'
    term = index
    candidate_path = directory / 'run/terms' / f'{term:02d}' / 'candidate-policy.json'
    binding = {'parent_frozen_sha256': file_sha256(directory / 'run/frozen.json'),
               'old_policy_sha256': digest(old),
               'candidate_sha256': file_sha256(candidate_path) if candidate_path.exists() else None}
    if target.exists():
        decision = read_json(target)
        if decision['binding'] != binding:
            raise ValueError('Decision no longer matches production or candidate')
        evidence = decision.get('evidence')
        if evidence:
            trial_root = root / 'trials' / f'{index:03d}'
            for name, sha in evidence.items():
                if file_sha256(trial_root / name) != sha:
                    raise ValueError('Committed trial evidence changed')
        if decision['promoted'] != (decision['policy'] != old):
            raise ValueError('Decision promotion flag contradicts installed policy')
        if decision['policy'] != old:
            if not evidence:
                raise ValueError('Committed promotion lacks evidence')
            if validate_candidate(old, decision['policy'], config) != decision['policy']:
                raise ValueError('Committed policy is not canonical')
            checked = full_verdict(trial_root, settings, read_json(directory / 'config.json'))
            if not checked['promote'] or decision['policy'] != read_json(candidate_path):
                raise ValueError('Committed promotion lacks passing evidence')
        return decision
    decision = {'binding': binding, 'policy': old, 'promoted': False,
                'reason': 'no_valid_candidate', 'evidence': None}
    if candidate_path.exists():
        candidate = validate_candidate(old, read_json(candidate_path), config)
        receipt = read_json(candidate_path.with_name('candidate-policy-receipt.json'))
        if (receipt['candidate_digest'] != digest(candidate)
                or receipt['base_policy_digest'] != digest({k: v for k, v in old.items() if k != 'version'})):
            raise ValueError('Rule proposal receipt mismatch')
        trial_root = root / 'trials' / f'{index:03d}'
        cfg = read_json(directory / 'config.json')
        seeds = [cfg['seed'] + 10000 * (r + 1) + index for r in range(settings['replicas'])]
        if not (trial_root / 'request.json').exists():
            if trial_root.exists():
                if (trial_root / 'execute-once.lock').exists():
                    raise ValueError('Executed trial has lost its request')
                shutil.rmtree(trial_root)
            trial.prepare(directory, candidate, trial_root, rounds=settings['trial_rounds'],
                          seeds=seeds, wall_seconds=settings['wall_seconds_per_trial_arm'], meta_shard=index)
        request = read_json(trial_root / 'request.json')
        if (request['source_frozen_sha256'] != binding['parent_frozen_sha256']
                or request['meta_shard'] != index or request['seeds'] != seeds
                or request['rounds_per_arm'] != settings['trial_rounds']
                or request['wall_seconds_per_arm'] != settings['wall_seconds_per_trial_arm']
                or read_json(trial_root / 'candidate-policy.json') != candidate):
            raise ValueError('Trial request does not match the fixed transition')
        status_path = trial_root / 'status.json'
        status = read_json(status_path) if status_path.exists() else {}
        if status.get('status') != 'completed' and not (trial_root / 'execute-once.lock').exists():
            try:
                trial_execute(trial_root)
            except Exception as exc:
                # Never reroll a failed experiment. Keep its error as evidence.
                write_json(trial_root / 'automatic-failure.json', {'error': str(exc), 'retry_allowed': False})
            status = read_json(status_path) if status_path.exists() else {}
        if status.get('status') == 'completed':
            if (status.get('request_sha256') != file_sha256(trial_root / 'request.json')
                    or status.get('result_sha256') != file_sha256(trial_root / 'result.json')):
                raise ValueError('Completed trial receipt mismatch')
            reservation = Path(request['source_partition']) / reservation_name(index)
            held = read_json(reservation)
            if held != {'trial': str(trial_root), 'request_sha256': digest(request)}:
                raise ValueError('Meta shard reservation does not match trial')
            verdict = full_verdict(trial_root, settings, cfg)
            decision.update(verdict)
            decision.update(policy=candidate if verdict['promote'] else old, promoted=verdict['promote'],
                            evidence={n: file_sha256(trial_root / n)
                                      for n in ('request.json', 'result.json', 'status.json')})
        else:
            decision['reason'] = 'trial_failed_or_interrupted_keep_old'
    write_json(target, decision)
    return decision


def run(root, production_runner=None, trial_execute=None):
    root = output_path(root, label='recursive campaign')
    with campaign_lock(root):
        plan, config = verify_root(root)
        committed_plan = root / 'recursive-experiment.json'
        identity = {'plan_sha256': digest(plan)}
        if committed_plan.exists():
            if read_json(committed_plan) != identity:
                raise ValueError('Recursive experiment plan changed after execution began')
        else:
            if (root / 'generations').exists() or (root / 'decisions').exists():
                raise ValueError('Executed campaign lost its experiment identity')
            write_json(committed_plan, identity)
        settings = plan['settings']
        production_runner = production_runner or trial.run_branch
        trial_execute = trial_execute or trial.execute
        previous, policy = None, None
        for index in range(settings['cycles'] + 1):
            directory = prepare_generation(root, index, config, settings, previous, policy)
            # Publication is atomic. A crash before this point only leaves an
            # unactivated prepared checkpoint; resume verifies and publishes it.
            active = root / 'active-generation.json'
            activation = {'generation': index, 'directory': str(directory),
                          'installation_sha256': file_sha256(directory / 'generation.json')}
            if not active.exists() or read_json(active)['generation'] < index:
                write_json(active, activation)
            elif read_json(active)['generation'] == index and read_json(active) != activation:
                raise ValueError('Active generation receipt changed')
            status_path = directory / 'run/status.json'
            terminal = status_path.exists() and read_json(status_path).get('status') == 'pilot_iterations_complete'
            if not terminal:
                # run_branch uses exclusive logs; archive previous attempts before resume.
                log = directory / 'process.log'
                if log.exists():
                    n = len(list(directory.glob('process-*.log')))
                    log.rename(directory / f'process-{n:03d}.log')
                    for name in ('process', 'process-attempts'):
                        prior_receipt = directory / (name + '.json')
                        if prior_receipt.exists():
                            prior_receipt.rename(directory / f'{name}-resume-{n:03d}.json')
                receipt = production_runner({'directory': str(directory), 'arm': 'production', 'replica': index},
                                            root, settings['wall_seconds_per_production_segment'])
                write_json(directory / 'process.json', receipt)
                if receipt['exit_code'] or receipt['timed_out']:
                    from controller.experiment_costs import campaign_costs, safe_report
                    safe_report(root / 'cost-summary.json', lambda: campaign_costs(root))
                    raise RuntimeError('Production segment paused; resume the same campaign')
            checkpoint = completed_checkpoint(directory)
            if index == 0:
                initial_state(root)
            if policy is not None and checkpoint['policy_state'] != policy:
                raise ValueError('Production rules changed outside an atomic installation')
            if previous and read_json(directory / 'run/frozen.json')['code_sha256'] != read_json(previous / 'run/frozen.json')['code_sha256']:
                raise ValueError('Runtime or external benchmark code changed across production generations')
            if index < settings['cycles']:
                decision = choose_policy(root, index, directory, settings, trial_execute)
                previous, policy = directory, decision['policy']
                print(f"Rule cycle {index}: {decision['reason']}; promoted={decision['promoted']}", flush=True)
        result = {'status': 'completed', 'automatic_rule_promotion': True,
                  'completed_cycles': settings['cycles'], 'final_generation': str(directory),
                  'final_policy_sha256': digest(checkpoint['policy_state']),
                  'promotions': sum(read_json(root / 'decisions' / f'{i:03d}.json')['promoted']
                                    for i in range(settings['cycles'])),
                  'audit_and_test_used_for_promotion': False,
                  'claim': 'bounded adaptive rule evolution; no statistical generalization guarantee'}
        write_json(root / 'recursive-result.json', result)
        from controller.experiment_costs import campaign_costs
        campaign_costs(root)
        return result
