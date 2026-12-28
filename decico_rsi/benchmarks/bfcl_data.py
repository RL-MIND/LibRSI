"""Bounded Teacher task author -> Student-first TS solvers -> independent admission.

The only task/evidence input is improve_rows and their observed failures. This
module never opens selection, audit, sealed_test or their result directories.
"""
import json
import time
from pathlib import Path
from jsonschema.exceptions import ValidationError, SchemaError
from budgets import ceiling
from infra import InspectionRequired
from common import digest, file_sha256, read_json, read_jsonl, write_json, write_jsonl, is_validation_group
from benchmarks.bfcl_partition import CATEGORIES
from benchmarks.bfcl_multiturn_samples import failure_file
from benchmarks.bfcl_tasks import SYSTEM, compile_task, validate_sample


def add_replay(samples, rows, failures, config):
    """Fill stability coverage with declared improve-label replay, not fake episodes."""
    from benchmarks.bfcl_tasks import replay_samples
    settings = config['bfcl_only']['generation'].get('replay', {})
    if not settings.get('enabled'):
        return []
    known = {s['sample_id'] for s in samples}
    candidates = [s for row in rows if ('bfcl', str(row['task_id'])) not in failures
                  for s in replay_samples(row)]
    candidates = [s for s in candidates if s['sample_id'] not in known]
    chosen = []
    for _ in range(len(candidates) if settings['max_samples'] is None else settings['max_samples']):
        current = samples + chosen
        if not candidates:
            break
        def score(sample):
            same = [s for s in current if s['category'] == sample['category']]
            side = is_validation_group(sample['split_group'])
            sides = {is_validation_group(s['split_group']) for s in same}
            groups = {s['split_group'] for s in same}
            return (side not in sides, len(groups) < config['bfcl_only']['generation']['minimum_groups_per_category']
                    and sample['split_group'] not in groups,
                    len(same) < config['bfcl_only']['generation']['minimum_samples_per_category'],
                    -len(same), digest([config['seed'], sample['sample_id']]))
        best = max(candidates, key=score)
        coverage_missing = any(not {False, True} <= {
            is_validation_group(s['split_group']) for s in current if s['category'] == c}
            or len([s for s in current if s['category'] == c]) < config['bfcl_only']['generation']['minimum_samples_per_category']
            or len({s['split_group'] for s in current if s['category'] == c}) < config['bfcl_only']['generation']['minimum_groups_per_category']
            for c in config['bfcl_only']['categories'])
        if not coverage_missing and len(current) >= config['qualification']['min_samples']:
            break
        chosen.append(best); candidates.remove(best)
    return chosen


def verified_stage(directory, request, compute, *, interrupted_result=None):
    """Do not repurchase an externally ambiguous author/solver call on restart."""
    from controller.stage_journal import run_once, IncompleteStageError, StageIntegrityError
    directory = Path(directory)
    from infra import PreDispatchError
    from benchmarks.data_episode_journal import recover
    recover(directory, request)
    safe = directory/'pre-dispatch-failure.json'
    def empty_episode():
        episode = directory.parent/'episode'
        return (directory.name == 'answer-stage' and not any(
            (episode/name).exists() for name in ('partial-trajectory.json', 'static-generation.json', 'events.jsonl')))
    if (directory/'request.json').exists() and not (directory/'result.json').exists():
        record = read_json(directory/'request.json')
        if record['sha256'] != digest(request) or digest(record['request']) != digest(request):
            raise StageIntegrityError('BFCL generation stage request changed: ' + str(directory))
        from modeling.generation_failure import stage_replay
        if not stage_replay(directory, request) and not (safe.exists() and read_json(safe)['request_sha256'] == digest(request) and empty_episode()):
            if interrupted_result is None:
                raise IncompleteStageError('BFCL generation stage needs inspection before retry: ' + str(directory))
            # The caller explicitly abandons this attempt. Never issue another
            # model call for an interrupted request whose completion is unknown.
            recovery = directory/'interrupted-failure.json'
            receipt = {'request_sha256': digest(request), 'original_request': record,
                       'result': interrupted_result, 'completion_dispatched': 'unknown',
                       'redispatched': False}
            if recovery.exists() and read_json(recovery) != receipt:
                raise StageIntegrityError('Interrupted stage resolution changed: ' + str(directory))
            write_json(recovery, receipt)
            return run_once(directory, request, lambda: interrupted_result)
    try:
        return run_once(directory, request, compute)
    except PreDispatchError as exc:
        if empty_episode():
            write_json(safe, {'request_sha256': digest(request), 'error': str(exc),
                             'completion_dispatched': False})
        raise


def readiness(samples, initial_ids, config):
    from strategies.model_policy import qualify
    q, settings = config['qualification'], config['bfcl_only']['generation']
    result = qualify(samples, q['min_samples'], q['min_tasks'], q['min_domains'], q['min_failure_types'])
    groups = {s['split_group'] for s in samples}
    category = {c: [s for s in samples if s['category'] == c] for c in config['bfcl_only']['categories']}
    coverage = {c: {'samples': len(v), 'groups': len({s['split_group'] for s in v}),
                   'train_groups': len({s['split_group'] for s in v if not is_validation_group(s['split_group'])}),
                   'validation_groups': len({s['split_group'] for s in v if is_validation_group(s['split_group'])})}
                for c, v in category.items()}
    correction = [s for s in samples if (s.get('origin') == 'bfcl_correction' and s.get('pair_kind') != 'guided_positive')
                  or (s.get('origin') == 'rerest_student' and s.get('verification', {}).get('failed_episode'))
                  or s.get('rejected')]
    correction_groups = len({s['split_group'] for s in correction})
    train_correction = [s for s in correction if not is_validation_group(s['split_group'])]
    validation_correction = [s for s in correction if is_validation_group(s['split_group'])]
    train_correction_groups = len({s['split_group'] for s in train_correction})
    min_correction = int(settings.get('minimum_correction_samples', 0))
    min_correction_groups = int(settings.get('minimum_correction_groups', 0))
    deficits = {'samples': max(0, q['min_samples'] - len(samples)),
                'tasks': max(0, q['min_tasks'] - result['tasks']),
                'domains': max(0, q['min_domains'] - len(result['domains'])),
                'groups': max(0, q['min_tasks'] - len(groups)),
                'failure_types': max(0, q['min_failure_types'] - len(result['failure_types'])),
                'correction_samples': max(0, min_correction - len(correction)),
                'correction_groups': max(0, min_correction_groups - correction_groups),
                # Existing correction floors must be met by gradient-bearing data.
                'train_correction_samples': max(0, min_correction - len(train_correction)),
                'train_correction_groups': max(0, min_correction_groups - train_correction_groups),
                'new_train_samples': max(0, config['data_training']['min_new_verified_train_samples'] - sum(
                    s['sample_id'] not in initial_ids and not is_validation_group(s['split_group']) for s in samples))}
    for c, v in coverage.items():
        deficits[c + '/samples'] = max(0, settings['minimum_samples_per_category'] - v['samples'])
        deficits[c + '/groups'] = max(0, settings['minimum_groups_per_category'] - v['groups'])
        deficits[c + '/train'] = int(v['train_groups'] == 0)
        deficits[c + '/validation'] = int(v['validation_groups'] == 0)
    from benchmarks.data_readiness_policy import apply
    effective, amendment = apply(deficits, coverage, samples, config)
    return {**result, 'ready': result['qualified'] and not any(effective.values()), 'deficits': effective,
            'original_deficits': deficits, 'readiness_amendment': amendment,
            'category_coverage': coverage, 'independent_task_groups': len(groups),
            'new_synthetic_samples': sum(s['sample_id'] not in initial_ids for s in samples),
            'correction_samples': len(correction), 'correction_groups': correction_groups,
            'train_correction_samples': len(train_correction),
            'train_correction_groups': train_correction_groups,
            'validation_correction_samples': len(validation_correction),
            'validation_correction_groups': len({s['split_group'] for s in validation_correction}),
            'correction_floor_scope': 'training_subset',
            'positive_samples': len(samples) - len(correction)}


def catalog(parent, rows, category):
    from benchmarks.bfcl_multiturn import is_multiturn
    if is_multiturn(parent):return parent['tools']
    # Tools are grounded ONLY in supplied improve examples. No Teacher code or
    # arbitrary tool definitions are admitted. Same-name incompatible schemas
    # cannot silently replace the parent's definition.
    chosen = {t['function']['name']: t for t in parent['tools']}
    if 'multiple' not in category:
        name = parent['expected_calls'][0]['name'] if parent['expected_calls'] else sorted(chosen)[0]
        return [chosen[name]]
    for row in sorted(rows, key=lambda r: digest([parent['task_id'], r['task_id']])):
        for tool in row['tools']:
            chosen.setdefault(tool['function']['name'], tool)
        if len(chosen) >= 4:
            break
    # Bound context without losing the failed parent's first referenced tool.
    required = parent['expected_calls'][0]['name'] if parent['expected_calls'] else next(iter(chosen))
    names = [required] + sorted(n for n in chosen if n != required)
    return [chosen[n] for n in names[:6]]


def sample_semantic_identity(sample, allowed):
    """Derive dedup metadata without mutating a hash-bound source sample."""
    if sample.get('semantic_identity'):
        return sample['semantic_identity']
    if sample.get('origin') != 'rerest_student':
        raise ValueError('Unknown BFCL pool origin without semantic identity')
    from librsi.operators.rerest_samples import validate_sample
    validate_sample(sample, allowed, role='student')
    row = allowed[(sample['task']['domain'], str(sample['task']['task_id']))]
    from benchmarks.scoring import canonical_answer
    # Same exact static-task identity formula used by bfcl_tasks.compile_task.
    return digest([row['category'], sorted(canonical_answer(row), key=digest),
                   sorted(row['tools'], key=lambda t: t['function']['name'])])


def run(state, diagnosis, improve_rows, pool_path, config, output, *, run_root=None, on_progress=None,
        harness_policy=None):
    from operators.data_rsi import DataPreparationDeferred
    from benchmarks.bfcl_solver import run as solve_task, correct as correct_parent
    from benchmarks.scoring import canonical_answer
    from modeling import client
    from learning.source_provenance import build as provenance
    from learning.snapshot import build as snapshot
    from learning.pool_dedup import deduplicate
    if config.get('domains') != ['bfcl'] or any(r.get('split_role') != 'improve' or r['domain'] != 'bfcl' for r in improve_rows):
        raise ValueError('BFCL generation accepts improve-only inputs')
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    run_root = Path(run_root) if run_root else output.parent
    settings = config['bfcl_only']['generation']
    allowed = {('bfcl', str(r['task_id'])): r for r in improve_rows}
    from learning.ordered_pool import load as load_learning_pool, save as save_learning_pool
    initial = load_learning_pool(pool_path) if pool_path else []
    for item in initial: validate_sample(item, allowed)
    binding = digest([state, diagnosis, improve_rows, initial, config, harness_policy])
    from benchmarks.preparation_stop_policy import load as load_stop_policy
    stop_policy = load_stop_policy(run_root, output)
    progress_path = output/'progress.json'
    progress = read_json(progress_path) if progress_path.exists() else {
        'signature': binding, 'samples': initial, 'initial_ids': [s['sample_id'] for s in initial],
        'active_seconds': 0, 'completed_actions': [], 'output_tokens': 0, 'rejected': [], 'generated': 0,
        'correction_completed': [], 'correction_rejected': []}
    progress.setdefault('correction_completed', [])
    progress.setdefault('correction_rejected', [])
    if progress['signature'] != binding:
        raise InspectionRequired('Preparation inputs changed; inspect the original input binding before resuming')
    samples = list(progress['samples'])
    for item in samples: validate_sample(item, allowed)
    initial_ids = set(progress['initial_ids'])
    started = time.monotonic()
    prior_active_seconds = progress['active_seconds']
    remaining_seconds = max(0, ceiling(config['data_training']['max_seconds']) - progress['active_seconds'])
    pool = output/'pool.jsonl'
    from benchmarks.training_transition import load as load_transition, apply as apply_transition, ready as training_ready
    transition = load_transition(pool)
    def save():
        nonlocal samples
        samples, _ = deduplicate(samples, config['qualification'], strict=True)
        save_learning_pool(output/'verified-library.jsonl', samples)
        selected, manifest = snapshot(samples, config['fixed1']['snapshot'], config['seed'])
        save_learning_pool(pool, selected); write_json(output/'snapshot-manifest.json', manifest)
        status = apply_transition(readiness(selected, initial_ids, config), transition)
        progress['samples'] = samples
        progress['active_seconds'] = prior_active_seconds + time.monotonic() - started
        write_json(progress_path, progress)
        write_json(output/'readiness.json', status)
        if on_progress: on_progress(str(output/'verified-library.jsonl'))
        return status
    status = save()
    parents, failures = [], {}
    for evidence in diagnosis.get('evidence', []):
        key = ('bfcl', str(evidence.get('task_id')))
        path = Path(evidence.get('episode_dir') or '')/'outcome.json'
        if evidence.get('domain') != 'bfcl' or key not in allowed or not path.is_file(): continue
        result = read_json(path)
        if result.get('domain') == 'bfcl' and str(result.get('task_id')) == key[1] and result.get('resolved') is False and not result.get('error'):
            if key not in failures: parents.append(allowed[key])
            failures[key] = path
    # Interleave validation/training parents and categories; all group IDs are
    # inherited, never manufactured to satisfy the independent-group floor.
    buckets = {}
    for parent in parents:
        buckets.setdefault((parent['category'], is_validation_group(parent['split_group'])), []).append(parent)
    for bucket in buckets.values():
        bucket.sort(key=lambda p: digest([config['seed'], p['task_id']]))
    parents = []
    for index in range(max((len(b) for b in buckets.values()), default=0)):
        for key in sorted(buckets):
            if index < len(buckets[key]): parents.append(buckets[key][index])
    parents = parents[:settings['max_parents']]
    # Same-task corrections first: reuse the real improve failure and run only
    # the retry branches on that exact task. A sample is stored only when the
    # corrected answer is independently verified and shares the same prompt.
    correction = settings.get('correction', {})
    correction_completed = set(progress.get('correction_completed', []))
    correction_rejected = list(progress.get('correction_rejected', []))
    from controller.learning_schedule import correction_order
    correction_parents = correction_order(parents, run_root, output, config['seed'])
    correction_max_parents = correction.get('max_parents', len(correction_parents))
    correction_seconds = min(ceiling(correction.get('max_seconds')), remaining_seconds)
    correction_deadline = started + correction_seconds
    for parent in correction_parents[:correction_max_parents]:
        if (stop_policy or transition) and training_ready(status):
            break  # Only after save() has committed the previous task and full readiness.
        parent_key = str(parent['task_id'])
        if parent_key in correction_completed:
            continue
        if time.monotonic() >= correction_deadline:
            break
        failure_path = failures[('bfcl', parent_key)]
        failed_episode = Path(failure_path).parent
        failed_outcome = read_json(failure_path)
        if not (failed_episode/'static-generation.json').is_file():
            termination = failed_outcome.get('termination') or {}
            if (termination.get('scoring_policy') != 'task_failure'
                    or termination.get('type') not in {
                        'context_overflow', 'task_timeout', 'generation_repetition',
                        'tool_loop_exhausted'}):
                raise InspectionRequired('Missing generation evidence for correction: ' + str(failed_episode))
            # Terminal task failures remain scored failures and generation
            # parents. Without a complete response they cannot form a verified
            # same-task correction pair; never invent a rejected response.
            correction_completed.add(parent_key)
            correction_rejected.append({'parent_task_id': parent_key,
                'reason': 'terminal_failure_without_generation',
                'termination_type': termination['type'],
                'failure_sha256': file_sha256(failure_path), 'attempts': []})
            progress['correction_completed'] = sorted(correction_completed)
            progress['correction_rejected'] = correction_rejected
            status = save()
            continue
        correction_dir = output/'correction'/digest([config['seed'], parent_key])[:20]
        request = {'parent': parent, 'failure_sha256': file_sha256(failure_path),
                   'failed_generation_sha256': file_sha256(failure_file(parent, failed_episode)),
                   'config_sha256': digest(config),
                   'harness_policy_sha256': digest(harness_policy)}
        contract = correction_dir/'contract.json'
        if contract.exists() and read_json(contract) != request:
            raise InspectionRequired('Correction inputs changed; inspect the original correction contract')
        write_json(contract, request)
        # The solver journals individual calls. Never freeze an incomplete
        # multi-attempt return as a completed outer stage.
        outcome = correct_parent(
            state, parent, failed_episode, failed_outcome, config, correction_dir,
            run_root, samples, deadline=correction_deadline, harness_policy=harness_policy)
        if not outcome['complete']:
            save()
            break
        produced = outcome.get('samples') or []
        samples.extend(produced)
        correction_completed.add(parent_key)
        if not produced:
            correction_rejected.append({'parent_task_id': parent_key,
                'reason': 'correction_task_failure' if outcome.get('task_failure') else 'no_verified_correction',
                'task_failure': outcome.get('task_failure'), 'attempts': outcome.get('attempts', [])})
        progress['correction_completed'] = sorted(correction_completed)
        progress['correction_rejected'] = correction_rejected
        status = save()
    replay = [] if (stop_policy or transition) and training_ready(status) else add_replay(samples, improve_rows, set(failures), config)
    samples.extend(replay)
    status = save()
    reachable_correction_groups = {s['split_group'] for s in samples
        if (s.get('origin') == 'bfcl_correction' and s.get('pair_kind') != 'guided_positive') or s.get('rejected')}
    skipped_corrections = {r['parent_task_id'] for r in correction_rejected
                          if r['reason'] == 'terminal_failure_without_generation'}
    reachable_correction_groups.update(p['split_group'] for p in parents
                                      if str(p['task_id']) not in skipped_corrections)
    reachable_train_correction_groups = {g for g in reachable_correction_groups if not is_validation_group(g)}
    feasibility = {'available_failure_parent_groups': len({p['split_group'] for p in parents}),
        'reachable_correction_group_upper_bound': len(reachable_correction_groups),
        'required_correction_groups': settings.get('minimum_correction_groups', 0),
        'reachable_train_correction_group_upper_bound': len(reachable_train_correction_groups),
        'required_train_correction_groups': settings.get('minimum_correction_groups', 0),
        'replay_samples_added': len(replay), 'thresholds_relaxed': False}
    write_json(output/'feasibility.json', feasibility)
    completed = set(progress['completed_actions'])
    semantics = {sample_semantic_identity(s, allowed) for s in samples}
    old_calls = {digest(sorted(canonical_answer(r), key=digest)) for r in improve_rows}
    from benchmarks.data_generation_schedule import actions as generation_actions
    for visit,parent in generation_actions(parents,lambda:samples,settings,completed):
        if len(reachable_train_correction_groups) < settings.get('minimum_correction_groups', 0):
            break
        if training_ready(status): break
        action_key = digest([parent['task_id'], visit])
        if action_key in completed: continue
        if time.monotonic() - started >= remaining_seconds: break
        # Keep the generated task on the parent's failure surface instead
        # of rotating categories away from the observed failure.
        category = parent['category'] if parent['category'] in CATEGORIES else CATEGORIES[visit % len(CATEGORIES)]
        tools = catalog(parent, improve_rows, category)
        failure = failures[('bfcl', str(parent['task_id']))]
        failed = read_json(failure)
        directory = output/'generation'/action_key
        nonce = [str(output.resolve()), visit, parent['task_id']]
        visible = {'requested_category': category, 'parent_question': parent['messages'],
            'tool_catalog': tools, 'failure_labels': failed.get('failure_labels') or ['unresolved_task'],
            'generation_index': visit, 'instruction': 'Create new argument values or call combinations; not a copy.'}
        # Failed Student response is evidence; reference labels/answers are not
        # exposed to the Teacher, nor are any held-out rows or outcomes.
        failed_generation = failure.parent/'static-generation.json'
        if failed_generation.exists(): visible['failed_student_response'] = read_json(failed_generation)['response']
        from benchmarks.bfcl_multiturn import is_multiturn
        author_system = SYSTEM
        if is_multiturn(parent):
            from benchmarks.bfcl_multiturn_samples import SYSTEM as author_system
            visible.update(parent_question=parent['turns'], turn_count=len(parent['turns']),
                instruction='Choose a shorter executable curriculum prefix; do not invent reference labels.')
        def author():
            from librsi.operators.dynmeanbo_data import enabled, author as student_author
            if enabled(config):
                return student_author(state, [{'role':'system','content':author_system},
                    {'role':'user','content':json.dumps(visible,ensure_ascii=False)}],
                    (config['seed'] + int(action_key[:7],16)) % (2**31))
            try:
                with client.repetition_failure_scope():
                    message, usage, sha = client.data_chat(
                        [{'role':'system','content':author_system}, {'role':'user','content':json.dumps(visible,ensure_ascii=False)}],
                        model=client.DATA_MODEL, seed=(config['seed'] + int(action_key[:7],16)) % (2**31), temperature=.7)
            except client.ContextTooLongError as exc:
                from evaluation.runner import _apply_execution_failure
                failure_result = _apply_execution_failure({'domain':'bfcl', 'task_id':parent['task_id'],
                    'episode_dir':str(directory), 'detail':{}, 'output_tokens':0}, exc, config)
                if failure_result.get('error'):
                    raise
                return {'task_failure':failure_result, 'backend':'teacher'}
            return {'response':message,'usage':usage,'request_sha256':sha,'backend':'teacher'}
        authored = verified_stage(directory/'author-stage', visible, author)
        if authored.get('administrative_interruption'):
            progress.setdefault('administrative_interruptions',[]).append({'action':action_key,**authored['administrative_interruption']})
            completed.add(action_key);progress['completed_actions']=sorted(completed)
            status=save()
            continue
        if authored.get('task_failure'):
            progress['rejected'].append({'action':action_key, 'stage':'task_author',
                'reason':authored['task_failure']['termination']['type'],
                'task_failure':authored['task_failure']})
            completed.add(action_key);progress['completed_actions'] = sorted(completed)
            status = save()
            continue
        fresh, targets = [], []
        try:
            proposal = json.loads(authored['response']['content'])
            if not isinstance(proposal, dict) or proposal.get('category') != category: raise ValueError('Teacher changed the requested category')
            row = compile_task(parent, tools, proposal, nonce)
            if row['semantic_identity'] in semantics or digest(sorted(row['expected_calls'],key=digest)) in old_calls:
                raise ValueError('Task copies an existing improve request or previously generated semantic task')
            authored = {**authored,'proposal':proposal}
            write_json(directory/'author.json', authored)
            write_json(directory/'task.json', row)
            targets = [row]
        except (ValueError, TypeError, KeyError, ValidationError, SchemaError) as exc:
            progress['rejected'].append({'action':action_key,'stage':'task_validation','reason':str(exc)[:1200]})
        if targets:
            solved = solve_task(state, row, parent, tools, proposal, nonce, failure,
                directory/'author.json', config, directory/'solver', run_root, samples,
                deadline=started+remaining_seconds, harness_policy=harness_policy)
            if not solved['complete']:
                # Resume existing receipts without resampling or repurchasing calls.
                break
            write_json(directory/'solver-summary.json', solved)
            fresh = solved['samples']
            progress['generated'] += 1
            progress['output_tokens'] += solved['output_tokens']
            semantics.add(row['semantic_identity'])
        samples.extend(fresh)
        progress['output_tokens'] += authored['usage'].get('completion_tokens',0)
        completed.add(action_key);progress['completed_actions'] = sorted(completed)
        status = save()
    status = save()
    from librsi.operators.dynmeanbo_data import enabled as student_data_enabled
    summary = {'mode':('student_tasks_student_only_solvers' if student_data_enabled(config) else 'teacher_tasks_student_first_ts_solvers'),'readiness':status,'pool_size':len(read_jsonl(pool)),
        'library_size':len(samples),'new_samples':sum(s['sample_id'] not in initial_ids for s in samples),
        'synthetic_tasks':progress['generated'],'new_synthetic_samples':status['new_synthetic_samples'],
        'cycles':len(completed),'output_tokens':progress['output_tokens'],
        'validation':{'accepted':progress['generated'],'rejected':progress['rejected']},
        'working_pool':str(output/'verified-library.jsonl'),
        'teacher_role':('disabled' if student_data_enabled(config) else 'task_author_and_optional_ts_solver'),
        'solver':('student_only' if student_data_enabled(config) else 'student_first_then_ts'),
        'max_solver_retries':settings['max_solver_retries'],'audit_used':False,
        'feasibility':feasibility,
        'replay_samples':sum(s.get('origin') == 'bfcl_replay' for s in samples)}
    correction_samples = [s for s in samples if (s.get('origin') == 'bfcl_correction'
                          and s.get('pair_kind') != 'guided_positive') or s.get('rejected')]
    summary['correction_samples'] = len(correction_samples)
    summary['correction_groups'] = len({s['split_group'] for s in correction_samples})
    summary['positive_samples'] = len(samples) - len(correction_samples)
    summary.update({key: status[key] for key in (
        'train_correction_samples', 'train_correction_groups',
        'validation_correction_samples', 'validation_correction_groups', 'correction_floor_scope')})
    if stop_policy:
        summary['preparation_stop_policy'] = stop_policy
        summary['correction_not_executed'] = [str(p['task_id']) for p in correction_parents[:correction_max_parents]
            if str(p['task_id']) not in correction_completed]
        summary['preparation_stop_reason'] = 'full_readiness_satisfied' if status['ready'] else 'readiness_not_satisfied'
    if transition:
        summary['preparation_stop_reason'] = 'authorized_training_transition' if training_ready(status) else 'blocking_deficits_remain'
        summary['training_transition'] = transition
    summary['correction_rejected'] = correction_rejected
    summary['source_provenance'] = provenance(config,run_root,output,pool,initial)
    write_json(output/'summary.json',summary)
    if not training_ready(status):
        raise DataPreparationDeferred('BFCL verified data insufficient within bounded budget: '+str(status['deficits']))
    return {**state,'data_path':str(pool),'data_version':state.get('data_version',0)+1}, summary
