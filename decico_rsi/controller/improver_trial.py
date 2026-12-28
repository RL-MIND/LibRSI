"""Bounded, same-start rule experiments with a once-used meta partition.

Independent branches get equal round quotas and controller wall-time caps.
This does NOT claim identical token/GPU expenditure or causal proof from one
snapshot. No rule is installed and no audit/test outcome is evaluated here.
"""
import copy
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

from common import PROJECT, digest, file_sha256, read_json, read_jsonl, write_json, paired_episode_seed
from controller.rule_protocol import validate_candidate
from learning.scope import load_partition

# Copy durable consumed budgets as well as their receipts. Never translate the
# content identities inside these trees, or a scheduler revision could refill
# a Model context / Teacher campaign allowance.
DURABLE_DIRS = ('assistance', 'model-sessions', 'bayesian')


def durable_hashes(run):
    run = Path(run)
    return {name: tree_hashes(run / name) for name in DURABLE_DIRS if (run / name).exists()}


def copy_durable(source, destination):
    source, destination = Path(source), Path(destination)
    before = durable_hashes(source)
    for name in before:
        copy_tree(source / name, destination / name)
    if durable_hashes(source) != before or durable_hashes(destination) != before:
        raise ValueError('Durable operator budgets changed while cloning')
    return before


def tree_hashes(root):
    root = Path(root)
    if root.is_symlink() or any(p.is_symlink() for p in root.rglob('*')):
        raise ValueError('Trial inputs must not contain symlinks')
    return {str(p.relative_to(root)): file_sha256(p)
            for p in sorted(root.rglob('*')) if p.is_file()}


def runtime_hashes(root):
    # Python imports can generate caches before a CLI reaches its integrity
    # checks. These are derived files, never part of the executable source seal.
    return {name: sha for name, sha in tree_hashes(root).items()
            if '__pycache__' not in Path(name).parts and Path(name).suffix not in ('.pyc', '.pyo')}


def copy_tree(source, target):
    before = tree_hashes(source)
    shutil.copytree(source, target)
    if tree_hashes(source) != before or tree_hashes(target) != before:
        raise ValueError('Snapshot changed while copying')
    return before


def clone_checkpoint(checkpoint, directory, policy, source_run=None, isolate_service=False):
    """Copy all active state assets, never let branch writes reach source pools."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    clone = copy.deepcopy(checkpoint)
    translations = {}
    state = clone['state']
    for field in ('harness', 'adapter_path'):
        if state.get(field):
            source = Path(state[field]).resolve()
            target = directory / 'inputs' / field
            target.parent.mkdir(parents=True, exist_ok=True)
            copy_tree(source, target)
            translations[state[field]] = str(target.resolve())
    for field, value in [('accepted-pool', state.get('data_path')),
                         ('working-pool', clone.get('training_pool'))]:
        if value and value not in translations:
            source = Path(value)
            if source.is_symlink():
                raise ValueError('Pool cannot be a symlink')
            before = file_sha256(source)
            target = directory / 'inputs' / (field + '.jsonl')
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            if file_sha256(source) != before or file_sha256(target) != before:
                raise ValueError('Pool changed while copying')
            translations[value] = str(target.resolve())

    def relocate(value):
        if isinstance(value, str):
            return translations.get(value, value)
        if isinstance(value, list):
            return [relocate(v) for v in value]
        if isinstance(value, dict):
            return {k: relocate(v) for k, v in value.items()}
        return value

    clone = relocate(clone)
    if isolate_service and clone['state'].get('adapter_path'):
        # Distinct service identities bind to the copied adapter path. The
        # Model formal-context digest uses artifact content, never this alias.
        clone['state']['model'] = 'rsi-clone-' + digest([
            str(directory.resolve()), tree_hashes(clone['state']['adapter_path'])])[:24]
    clone.update(policy_state=copy.deepcopy(policy), pending_operator=None,
                 snapshot_state=None, prev_term_gain=None, final_rule_settlement=None)
    if source_run is not None:
        copy_durable(source_run, directory)
    write_json(directory / 'controller-state.json', clone)
    return clone


def prepare(campaign, candidate_policy, output, rounds=2, seeds=None, wall_seconds=7200, meta_shard=None):
    """Prepare only; no model requests and no reservation of the holdout yet."""
    from project_paths import output_path
    campaign, output = Path(campaign).resolve(), output_path(output, label='trial output')
    if output == campaign or campaign in output.parents:
        raise ValueError('Trial must live outside its source campaign')
    if output.exists():
        raise ValueError('Trial output already exists')
    if type(rounds) is not int or not 1 <= rounds <= 12:
        raise ValueError('Trial rounds must be 1..12')
    if type(wall_seconds) is not int or wall_seconds < 1:
        raise ValueError('Wall-time cap must be positive')
    run = campaign / 'run'
    frozen = read_json(run / 'frozen.json')
    checkpoint = read_json(run / 'controller-state.json')
    config = read_json(campaign / 'config.json')
    from controller.assistance_protocol import is_v2
    v2 = is_v2(config)
    if v2 and frozen.get('durable_state_sha256') != digest(durable_hashes(run)):
        raise ValueError('Source V2 consumed session budgets differ from frozen identity')
    from benchmarks.robust_gate import repeat_count
    repeats = repeat_count(config, 'meta_evaluation_repeats')
    if (frozen['config'] != config or frozen['final_state'] != checkpoint['state']
            or frozen['final_policy_state'] != checkpoint['policy_state']
            or frozen['history'] != checkpoint['history']
            or checkpoint.get('pending_operator') is not None
            or len(checkpoint['history']) != config['iterations']):
        raise ValueError('Source campaign must have an intact, completed frozen checkpoint')
    if read_json(run / 'status.json').get('status') not in ('iterations_complete', 'pilot_iterations_complete'):
        raise ValueError('Source campaign is not terminal')
    if read_json(run / 'experiment.json')['config'] != config:
        raise ValueError('Source experiment config mismatch')
    from controller.state_assets import fingerprint
    if frozen.get('state_assets') != fingerprint(checkpoint['state'], checkpoint.get('training_pool'),
                                                  run / 'synthetic/registry.jsonl'):
        raise ValueError('Source assets differ from frozen content identity')
    for relative, expected in read_json(campaign / 'source-manifest.json')['sha256'].items():
        if file_sha256(campaign / 'runtime' / relative) != expected:
            raise ValueError('Source runtime changed: ' + relative)
    # Use the same implementation as the source run, not a silently newer CLI.
    for file in PROJECT.rglob('*.py'):
        relative = file.relative_to(PROJECT)
        if 'tests' in relative.parts or '__pycache__' in relative.parts:
            continue
        if file_sha256(campaign / 'runtime' / relative) != file_sha256(file):
            raise ValueError('Trial runtime differs from source runtime: ' + str(relative))
    parts = load_partition(config)
    manifest = read_json(Path(config['data']) / 'manifest.json')
    if not parts.get('meta_eval') or manifest.get('meta_reservation') != 'before_learning_from_official_train':
        raise ValueError('A pre-learning meta_eval reservation is required; cannot reuse audit/test')
    from controller.meta_shards import select
    select(parts['meta_eval'], manifest, meta_shard)
    held_ids = {(r['domain'], str(r['task_id'])) for r in parts['meta_eval']}
    for pool in {checkpoint.get('training_pool'), checkpoint['state'].get('data_path')} - {None}:
        if any((s['task']['domain'], str(s['task']['task_id'])) in held_ids for s in read_jsonl(pool)):
            raise ValueError('Meta tasks have entered a training pool')
    policy = validate_candidate(checkpoint['policy_state'], candidate_policy, config)
    seeds = list(seeds) if seeds is not None else [config['seed'] + 10000, config['seed'] + 20000]
    if (not seeds or any(type(s) is not int or s < 0 for s in seeds)
            or len(set(seeds)) != len(seeds) or len(seeds) > 8):
        raise ValueError('Need 1..8 distinct nonnegative integer seeds')
    output.mkdir(parents=True)
    copy_tree(campaign / 'runtime', output / 'runtime')
    copy_tree(Path(config['data']), output / 'partition')
    # A persistent immutable snapshot separates preparation from future source changes.
    snapshot = clone_checkpoint(checkpoint, output / 'snapshot', checkpoint['policy_state'],
                                source_run=run, isolate_service=v2)
    registry = run / 'synthetic' / 'registry.jsonl'
    if registry.exists():
        target = output / 'snapshot' / 'synthetic' / 'registry.jsonl'
        target.parent.mkdir(parents=True)
        shutil.copy2(registry, target)
        if file_sha256(target) != file_sha256(registry):
            raise ValueError('Registry changed while copying')
    write_json(output / 'candidate-policy.json', policy)
    initial = len(checkpoint['history'])
    configs = []
    for replica, seed in enumerate(seeds):
        for arm, rules in [('old', snapshot['policy_state']), ('new', policy)]:
            directory = output / f'replica-{replica}' / arm
            clone_checkpoint(snapshot, directory / 'run', rules,
                             source_run=output / 'snapshot', isolate_service=v2)
            if registry.exists():
                target = directory / 'run' / 'synthetic' / 'registry.jsonl'
                target.parent.mkdir(parents=True)
                shutil.copy2(output / 'snapshot' / 'synthetic' / 'registry.jsonl', target)
            cfg = copy.deepcopy(config)
            for key in ('bootstrap', 'evaluation_recovery', 'continuation_manifest'):
                cfg.pop(key, None)
            cfg.update(data=str(output / 'partition'), seed=seed,
                       iterations=initial + rounds, experiment_mode='pilot',
                       rule_revision_mode='frozen', rule_propose_at_end=False,
                       iteration_audit=False)
            if v2:
                cfg['operator_assistance']['execution_role'] = 'rule_trial'
                cfg['model_training_seed'] = config.get('model_training_seed', config['seed'])
            write_json(directory / 'config.json', cfg)
            configs.append({'replica': replica, 'arm': arm, 'seed': seed,
                            'directory': str(directory),
                            'config_sha256': file_sha256(directory / 'config.json'),
                            'initial_checkpoint_sha256': file_sha256(directory / 'run/controller-state.json'),
                            'inputs_sha256': digest(tree_hashes(directory / 'run/inputs')),
                            'durable_sha256': digest(durable_hashes(directory / 'run')),
                            'registry_sha256': file_sha256(target) if registry.exists() else None})
    request = {'schema_version': 1, 'source_campaign': str(campaign),
               'source_frozen_sha256': file_sha256(run / 'frozen.json'),
               'source_partition': str(Path(config['data']).resolve()),
               'partition_sha256': digest(tree_hashes(output / 'partition')),
               'runtime_sha256': digest(runtime_hashes(output / 'runtime')),
               'snapshot_sha256': digest(tree_hashes(output / 'snapshot')),
               'candidate_sha256': file_sha256(output / 'candidate-policy.json'),
               'source_code_sha256': frozen['code_sha256'],
               'initial_rounds': initial, 'rounds_per_arm': rounds,
               'wall_seconds_per_arm': wall_seconds, 'seeds': seeds, 'branches': configs,
               'evaluation_repeats': repeats, 'automatic_rule_promotion': False,
               'max_infrastructure_restarts_per_arm': 1,
               'max_meta_episodes': len(seeds) * repeats * 3 * len(select(parts['meta_eval'], manifest, meta_shard)),
               'meta_shard': meta_shard,
               'budget_scope': ('equal round quotas and active subprocess wall caps excluding resource queue wait; not identical compute cost'
                                if v2 else 'equal round quotas and subprocess wall caps, not identical compute cost')}
    write_json(output / 'request.json', request)
    return request


def run_branch(entry, root, wall_seconds):
    """Acquire V2 resources before starting the branch's active wall budget.

The parent retains the lease through both infrastructure attempts. Children
inherit its descriptor and enter their own service_lease without queueing again.
Legacy branches retain the existing subprocess wall-cap semantics.
    """
    from controller.assistance_protocol import is_v2
    from controller.service_lease import service_lease
    directory = Path(entry['directory'])
    config = read_json(directory / 'config.json')
    if not is_v2(config):
        return _run_branch(entry, root, wall_seconds)
    queued_at = time.monotonic()
    with service_lease(config, directory / 'resource-queue'):
        waiting = time.monotonic() - queued_at
        receipt = _run_branch(entry, root, wall_seconds)
        receipt.update(active_wall_seconds=receipt['elapsed_seconds'],
                       elapsed_seconds=time.monotonic() - queued_at,
                       resource_wait_seconds=waiting,
                       wall_cap_scope='active_subprocess_time_excludes_resource_queue',
                       wall_seconds_cap=wall_seconds)
        return receipt


def _run_branch(entry, root, wall_seconds):
    """One bounded infrastructure restart; never rerun a completed verdict.

    Both attempts share the original wall cap and durable iteration stages.
    Meta evaluation is outside this function and cannot be retried here.
    """
    directory = Path(entry['directory'])
    from project_paths import child_environment, output_path
    directory = output_path(directory, label='trial/production branch')
    env = child_environment()
    # model_rsi's names include the branch/output digest, so sharing this
    # explicitly configured storage root does not collide across branches.
    env.setdefault('DECICO_RSI_ADAPTER_ROOT', str(directory / 'adapters'))
    output_path(env['DECICO_RSI_ADAPTER_ROOT'], label='branch adapter root')
    started = time.monotonic()
    attempts = []
    code, timed_out = -1, False
    with (directory / 'process.log').open('x') as log:
        for attempt in range(2):
            remaining = wall_seconds - (time.monotonic() - started)
            if remaining <= 0:
                timed_out = True
                break
            launched_ns = time.time_ns()
            from controller.resource_locks import inherited_fds
            process = subprocess.Popen([sys.executable, str(root / 'runtime/rsi_loop.py'),
                                        '--config', str(directory / 'config.json'),
                                        '--output', str(directory / 'run')],
                                       env=env, stdout=log, stderr=subprocess.STDOUT,
                                       start_new_session=True,
                                       pass_fds=inherited_fds())
            write_json(directory / 'active-process.json', {
                'pid': process.pid, 'attempt': attempt, 'launched_ns': launched_ns,
                'remaining_wall_seconds': remaining})
            try:
                code = process.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                timed_out = True
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                code = process.wait()
            except BaseException:
                if process.poll() is None:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    process.wait()
                raise
            status_path = directory / 'run/status.json'
            fresh_pause = (status_path.exists()
                           and status_path.stat().st_mtime_ns >= launched_ns
                           and read_json(status_path).get('status') == 'PAUSED_RESOURCE')
            attempts.append({'attempt': attempt, 'pid': process.pid, 'exit_code': code,
                             'timed_out': timed_out, 'fresh_resource_pause': fresh_pause,
                             'elapsed_seconds': time.monotonic() - started})
            write_json(directory / 'process-attempts.json', attempts)
            if code == 0 or timed_out or not fresh_pause:
                break
    elapsed = time.monotonic() - started
    lease_path = directory / 'run/service-lease.json'
    waiting = read_json(lease_path).get('resource_wait_seconds', 0) if lease_path.exists() else 0
    return {'exit_code': code, 'timed_out': timed_out,
            'elapsed_seconds': elapsed, 'resource_wait_seconds': waiting,
            'active_wall_seconds': max(0, elapsed - waiting),
            'infrastructure_restarts': max(0, len(attempts) - 1), 'attempts': attempts}


def score_vector(summary, rows, expected_seeds):
    if summary.get('complete') is not True:
        raise ValueError('Incomplete meta evaluation')
    expected = {(r['domain'], str(r['task_id'])) for r in rows}
    result = {}
    for row in summary['results']:
        key = (row['domain'], str(row['task_id']))
        if (key in result or key not in expected or row.get('error')
                or type(row.get('resolved')) is not bool
                or row.get('seed') != expected_seeds[key]):
            raise ValueError('Invalid meta outcome identity/seed/error')
        result[key] = row['resolved']
    if set(result) != expected:
        raise ValueError('Meta outcome coverage differs')
    return result


def execute(output, branch_runner=None, evaluate=None):
    from project_paths import output_path
    root = output_path(output, label='trial execution')
    request = read_json(root / 'request.json')
    for name, key in [('runtime', 'runtime_sha256'), ('partition', 'partition_sha256'),
                      ('snapshot', 'snapshot_sha256')]:
        hashes = runtime_hashes(root / name) if name == 'runtime' else tree_hashes(root / name)
        if digest(hashes) != request[key]:
            raise ValueError('Prepared trial input changed: ' + name)
    if file_sha256(root / 'candidate-policy.json') != request['candidate_sha256']:
        raise ValueError('Candidate policy changed')
    if file_sha256(Path(request['source_campaign']) / 'run/frozen.json') != request['source_frozen_sha256']:
        raise ValueError('Source freeze changed after preparation')
    for entry in request['branches']:
        d = Path(entry['directory'])
        if (file_sha256(d / 'config.json') != entry['config_sha256']
                or file_sha256(d / 'run/controller-state.json') != entry['initial_checkpoint_sha256']
                or digest(tree_hashes(d / 'run/inputs')) != entry['inputs_sha256']):
            raise ValueError('Prepared branch inputs changed')
        if entry['registry_sha256'] and file_sha256(d / 'run/synthetic/registry.jsonl') != entry['registry_sha256']:
            raise ValueError('Prepared branch registry changed')
        if entry.get('durable_sha256') and digest(durable_hashes(d / 'run')) != entry['durable_sha256']:
            raise ValueError('Prepared branch consumed operator budgets changed')
    # Dependency checks happen before burning a holdout use.
    if evaluate is None:
        from evaluation.runner import evaluate
    if branch_runner is None:
        branch_runner = run_branch
    (root / 'execute-once.lock').open('x').close()
    # Reserve once per source partition, even across different frozen snapshots.
    # Never retry a failed trial against the same holdout to shop for an outcome.
    from controller.meta_shards import reservation_name
    reservation = Path(request['source_partition']) / reservation_name(request.get('meta_shard'))
    with reservation.open('x') as handle:
        import json
        json.dump({'trial': str(root), 'request_sha256': digest(request)}, handle)
    write_json(root / 'status.json', {'status': 'running', 'automatic_rule_promotion': False})
    try:
        completed = []
        for replica in range(len(request['seeds'])):
            order = ('old', 'new') if replica % 2 == 0 else ('new', 'old')
            for arm in order:
                entry = next(e for e in request['branches'] if e['replica'] == replica and e['arm'] == arm)
                receipt = branch_runner(entry, root, request['wall_seconds_per_arm'])
                d = Path(entry['directory'])
                write_json(d / 'process.json', receipt)
                if receipt['exit_code'] or receipt['timed_out']:
                    raise RuntimeError('Rule trial arm failed or exceeded budget; no comparison')
                state = read_json(d / 'run/controller-state.json')
                if (len(state['history']) != request['initial_rounds'] + request['rounds_per_arm']
                        or read_json(d / 'run/status.json')['status'] != 'pilot_iterations_complete'):
                    raise ValueError('Trial did not complete its fixed round quota')
                if read_json(d / 'run/frozen.json')['code_sha256'] != request['source_code_sha256']:
                    raise ValueError('Runtime code changed since source freeze')
                expected = (read_json(root / 'candidate-policy.json') if arm == 'new' else
                            read_json(root / 'snapshot/controller-state.json')['policy_state'])
                if state['policy_state'] != expected:
                    raise ValueError('Trial rules changed during branch improvement')
                completed.append({**entry, 'state': state['state'], 'process': receipt,
                                  'history': state['history'][request['initial_rounds']:]})
        # Only after every improvement branch finishes may meta outcomes be opened.
        replicas = []
        for replica, seed in enumerate(request['seeds']):
            branches = {e['arm']: e for e in completed if e['replica'] == replica}
            cfg = read_json(Path(branches['old']['directory']) / 'config.json')
            from controller.meta_shards import select
            rows = select(load_partition(cfg)['meta_eval'],
                          read_json(Path(cfg['data']) / 'manifest.json'), request.get('meta_shard'))
            states = {'initial': read_json(root / 'snapshot/controller-state.json')['state'],
                      **{a: e['state'] for a, e in branches.items()}}
            measurements = []
            task_measurements = []
            for repeat in range(request['evaluation_repeats']):
                effective = {**cfg, '_attempt': f'meta-{repeat}', '_temperature': cfg['eval_temperature']}
                expected_seeds = {(r['domain'], str(r['task_id'])): paired_episode_seed(r, effective) for r in rows}
                names = ('initial', 'old', 'new')
                offset = (replica + repeat) % 3
                scores = {}
                vectors = {}
                for arm in names[offset:] + names[:offset]:
                    from controller.service_lease import service_lease
                    from controller.call_meter import CallMeter, activate
                    evaluation_dir = root / 'meta-evaluation' / str(replica) / f'{arm}-{repeat}'
                    with service_lease(effective, evaluation_dir):
                        write_json(evaluation_dir / 'meta-dispatch.json', {
                            'status': 'started', 'reserved_episodes': len(rows),
                            'request_sha256': digest([rows, states[arm], effective])})
                        meter = CallMeter(evaluation_dir / 'calls.json', None)
                        with activate(meter), meter.phase('execution'):
                            summary = evaluate(rows, states[arm], effective, evaluation_dir)
                        write_json(evaluation_dir / 'summary.json', summary)
                        write_json(evaluation_dir / 'meta-dispatch.json', {
                            'status': 'completed', 'reserved_episodes': len(rows),
                            'request_sha256': digest([rows, states[arm], effective]),
                            'summary_sha256': file_sha256(evaluation_dir / 'summary.json')})
                    vector = score_vector(summary, rows, expected_seeds)
                    vectors[arm] = vector
                    if cfg.get('robust_gate'):
                        from benchmarks.meta import weighted_score
                        scores[arm] = weighted_score(rows, vector, cfg['robust_gate']['source_weights'])
                    else:
                        scores[arm] = sum(vector.values()) / len(rows)
                measurements.append(scores)
                task_measurements.append([{a: vectors[a][(r['domain'], str(r['task_id']))] for a in states} for r in rows])
            means = {a: sum(m[a] for m in measurements) / len(measurements) for a in states}
            replicas.append({'seed': seed, 'measurements': measurements, 'means': means,
                             'task_measurements': task_measurements,
                             'old_gain': means['old'] - means['initial'],
                             'new_gain': means['new'] - means['initial'],
                             'difference': means['new'] - means['old']})
        effect = sum(r['difference'] for r in replicas) / len(replicas)
        result = {'replicas': replicas, 'meta_rows': [{k: r[k] for k in ('domain','task_id','split_group') if k in r} for r in rows],
                  'mean_gain_difference': effect,
                  'recommendation': 'review_candidate' if effect > 0 and all(r['difference'] >= 0 for r in replicas) else 'keep_old',
                  'automatic_rule_promotion': False,
                  'claim': 'descriptive same-start trial; not a significance or broad generalization claim',
                  'costs': [{'replica': e['replica'], 'arm': e['arm'],
                            **e['process'], 'recorded_proxy_units': sum(h.get('cost_units', 0) or 0 for h in e['history'])}
                           for e in completed]}
        from controller.experiment_costs import trial_costs
        result['recorded_costs'] = trial_costs(root, request)
        write_json(root / 'result.json', result)
        write_json(root / 'status.json', {'status': 'completed', 'automatic_rule_promotion': False,
                                        'request_sha256': file_sha256(root / 'request.json'),
                                        'result_sha256': file_sha256(root / 'result.json')})
        return result
    except BaseException as exc:
        from controller.experiment_costs import trial_costs
        trial_costs(root, request)
        write_json(root / 'status.json', {'status': 'failed', 'error': str(exc),
                                         'holdout_reuse_allowed': False})
        raise
