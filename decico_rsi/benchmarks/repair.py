"""Failure-linked BFCL repair with independently checked, actual model outputs.

Variants are conservative metamorphic tasks: bijective tool renaming and/or
schema order permutation. References are transformed privately, never passed to
the author. All variants inherit the parent split_group (no independence inflation).
"""
import copy
import re
import time
from pathlib import Path
from common import digest, file_sha256, public_task, read_json, write_json
from benchmarks.runtime import run_episode, prompt
from benchmarks.scoring import response_calls, matches
from controller.stage_journal import run_once

VERSION = 'bfcl-observed-repair-v1'


def variant(parent, index):
    if parent['domain'] != 'bfcl' or parent['split_role'] != 'improve' or index not in range(3):
        raise ValueError('BFCL repair requires an improve parent and a bounded variant')
    row = copy.deepcopy(parent)
    if index in (1, 2):
        names = {t['function']['name']: 'repair_' + digest([parent['task_id'], index, t['function']['name']])[:12]
                 for t in row['tools']}
        def rewrite(text):
            for old in sorted(names, key=len, reverse=True):
                text = re.sub(r'(?<![\w.])' + re.escape(old) + r'(?![\w.])', names[old], text)
            return text
        for tool in row['tools']:
            tool['function']['name'] = names[tool['function']['name']]
            tool['function']['description'] = rewrite(tool['function'].get('description',''))
        for message in row['messages']:
            if not isinstance(message.get('content'), str):
                raise ValueError('BFCL repair supports text messages only')
            message['content'] = rewrite(message['content'])
        for call in row['expected_calls']:
            call['name'] = names[call['name']]
    row['tools'] = list(reversed(row['tools']))
    row['task_id'] = 'repair-' + digest([VERSION, parent, index])[:24]
    row['content_identity'] = digest([row['messages'], row['tools']])
    row['repair_parent'] = {'domain': parent['domain'], 'task_id': str(parent['task_id']), 'index': index}
    return row


def verified_sample(row, parent, failure, episode, labels):
    ident = row.get('repair_parent') or {}
    if type(ident.get('index')) is not int or row != variant(parent, ident['index']):
        raise ValueError('BFCL repair task differs from its improve parent')
    failed = read_json(failure)
    if (failed.get('resolved') is not False or failed.get('error')
            or failed.get('domain') != 'bfcl'
            or str(failed.get('task_id')) != str(parent['task_id'])):
        raise ValueError('Repair parent lacks an observed failure')
    generation = read_json(Path(episode) / 'static-generation.json')
    outcome = read_json(Path(episode) / 'outcome.json')
    if (outcome.get('error') or outcome.get('resolved') is not True
            or outcome.get('domain') != row['domain']
            or str(outcome.get('task_id')) != str(row['task_id'])
            or not matches(row, response_calls(generation['response']))):
        raise ValueError('BFCL response did not independently verify')
    result = {'task': public_task(row), 'split_group': parent['split_group'], 'split_role': 'improve',
        'origin': 'bfcl_repair', 'messages': generation['messages'], 'target': generation['response'],
        'tools': None, 'failure_labels': sorted(set(labels)),
        'verification': {'resolved': True, 'alignment_version': VERSION,
            'episode': str(Path(episode).resolve()), 'generation_sha256': file_sha256(Path(episode)/'static-generation.json'),
            'outcome_sha256': file_sha256(Path(episode)/'outcome.json'),
            'parent_failure': str(Path(failure).resolve()), 'failure_sha256': file_sha256(failure),
            'parent': row['repair_parent'], 'task_sha256': digest(row),
            # The standalone trainer does not receive the improve partition.
            # Seal its parent definition as verification-only metadata so it can
            # reconstruct the task and recheck the actual completion. These
            # reference answers never enter messages/target or model encoding.
            'parent_task': copy.deepcopy(parent), 'parent_task_sha256': digest(parent)}}
    result['sample_id'] = digest([VERSION, result])
    return result


def validate_sample(sample, allowed):
    try:
        proof = sample['verification']; ident = proof['parent']
        if (sample.get('origin') != 'bfcl_repair' or sample.get('split_role') != 'improve'
                or proof.get('resolved') is not True or proof.get('alignment_version') != VERSION
                or ident.get('domain') != 'bfcl' or type(ident.get('index')) is not int):
            raise ValueError('Invalid BFCL repair verification contract')
        parent = allowed.get(('bfcl', ident['task_id']))
        if parent is None: raise ValueError('Unknown BFCL repair parent')
        row = variant(parent, ident['index'])
        if file_sha256(proof['parent_failure']) != proof['failure_sha256']:
            raise ValueError('Repair parent failure evidence changed')
        rebuilt = verified_sample(row, parent, proof['parent_failure'], proof['episode'], sample['failure_labels'])
        if 'parent_task' not in proof and 'parent_task_sha256' not in proof:
            # Existing V1 samples remain verifiable when their original improve
            # parent is supplied. They can be upgraded explicitly without any
            # new model calls; do not silently rewrite an accepted pool.
            rebuilt = _without_parent_snapshot(rebuilt)
        if rebuilt != sample: raise ValueError('BFCL repair content or evidence changed')
    except (KeyError, TypeError, OSError) as exc:
        raise ValueError('Incomplete BFCL repair evidence; re-extract or upgrade from original improve parents') from exc


def _without_parent_snapshot(sample):
    legacy = copy.deepcopy(sample)
    legacy['verification'].pop('parent_task')
    legacy['verification'].pop('parent_task_sha256')
    legacy.pop('sample_id')
    legacy['sample_id'] = digest([VERSION, legacy])
    return legacy


def upgrade_training_sample(sample, allowed):
    """Recheck a legacy V1 sample and return a self-contained training record.

    The caller must provide the ORIGINAL improve parents and retain the original
    episode/failure evidence. Write the result to a new pool with a migration
    receipt; never edit a formally accepted snapshot in place. No LLM call or
    production artifact mutation occurs here. Fully upgraded records are stable.
    """
    validate_sample(sample, allowed)
    proof = sample['verification']; ident = proof['parent']
    parent = allowed[('bfcl', ident['task_id'])]
    upgraded = verified_sample(variant(parent, ident['index']), parent,
                               proof['parent_failure'], proof['episode'], sample['failure_labels'])
    validate_training_sample(upgraded)
    return upgraded


def validate_training_sample(sample):
    """Admit a BFCL repair only after independently rebuilding its full proof."""
    proof = sample.get('verification') or {}
    parent = proof.get('parent_task')
    if not isinstance(parent, dict) or proof.get('parent_task_sha256') != digest(parent):
        raise ValueError('BFCL repair training requires a sealed parent task; use '
                         'upgrade_training_sample with the original improve partition and evidence')
    if parent.get('domain') != 'bfcl' or parent.get('split_role') != 'improve':
        raise ValueError('BFCL repair training parent must be an improve task')
    validate_sample(sample, {('bfcl', str(parent.get('task_id'))): parent})


def run(state, diagnosis, rows, config, output, run_root, deadline, *, existing_samples=None):
    from librsi.operators import student_data_routing as source_router
    from controller import decision_router
    if decision_router.tree_enabled(config):
        return _run_tree(state, diagnosis, rows, config, output, run_root, deadline,
                         list(existing_samples or []))
    from modeling import client
    settings = config['fixed1']['bfcl_repair']
    allowed = {(r['domain'], str(r['task_id'])): r for r in rows if r['split_role'] == 'improve'}
    evidence = sorted(diagnosis.get('evidence', []), key=lambda e: digest([e.get('domain'),e.get('task_id')]))
    samples, selected = [], set()
    for evidence_row in evidence:
        key = (evidence_row.get('domain'), str(evidence_row.get('task_id')))
        if key[0] != 'bfcl' or key not in allowed or key in selected: continue
        failure = Path(evidence_row.get('episode_dir') or '') / 'outcome.json'
        if not failure.is_file(): continue
        observed = read_json(failure)
        if observed.get('resolved') is not False or observed.get('error'): continue
        if (observed.get('domain'),str(observed.get('task_id'))) != key: raise ValueError('BFCL failure identity mismatch')
        selected.add(key); parent = allowed[key]
        labels = evidence_row.get('failure_labels') or observed.get('failure_labels') or ['unresolved_task']
        for index in range(settings['variants_per_task']):
            if time.monotonic() >= deadline: return samples
            row = variant(parent, index)
            directory = Path(output)/row['task_id']
            for attempt in range(settings['max_attempts_per_variant']):
                if time.monotonic() >= deadline: return samples
                decision = source_router.choose(config, run_root,
                    decision_id='bfcl-repair:'+digest([str(Path(output).resolve()), row, attempt]),
                    node='data.bfcl.initial' if attempt == 0 else 'data.bfcl.after_failure',
                    counts={label:1 for label in labels},
                    legal_actions=['student_initial'] if attempt == 0 else ['student_retry','teacher_sample'],
                    seed=config['seed'], context={'task': digest(row), 'parent_failure': file_sha256(failure)})
                teacher = decision['action'] == 'teacher_sample'
                active_state = {**state, 'model': client.DATA_MODEL} if teacher else state
                active_config = {**config, '_execution_backend': 'teacher' if teacher else 'student',
                                 '_temperature': 0.0, 'seed': config['seed'] + attempt}
                episode = directory/f'attempt-{attempt}'
                result = run_once(episode/'stage', {'row':row,'state':active_state,'config':active_config},
                                 lambda: run_episode(row,active_state,active_config,episode))
                success = result.get('resolved') is True and not result.get('error')
                source_router.observe(config,run_root,decision,success,
                    reason='independent_static_match',evidence={'episode':str(episode)})
                if success:
                    samples.append(verified_sample(row,parent,failure,episode,labels)); break
        if len(selected) >= settings['max_tasks']: break
    write_json(Path(output)/'summary.json',{'parents':len(selected),'verified_samples':len(samples),
        'method':VERSION,'note':'Metamorphic repair, not unrestricted semantic task synthesis'})
    return samples


def _run_tree(state, diagnosis, rows, config, output, run_root, deadline, existing_samples):
    """One actual source choice per variant/attempt, never one label per turn.

Different choices stay distinct, but parent-group dependence is explicit. A
successful static score alone is insufficient: independently verified content
must also be new relative to the frozen incoming pool and earlier actions.
"""
    from controller import decision_router
    from controller.belief_events import FAILURE_TYPES
    from controller.stage_journal import IncompleteStageError
    from learning.action_evidence import summarize, learning_context
    from learning.pool_dedup import content_key
    from learning.source_provenance import record_action
    from infra import InfraError, InspectionRequired
    from modeling import client

    output = Path(output)
    settings = config['fixed1']['bfcl_repair']
    contextual = getattr(decision_router, 'contextual_enabled', lambda c: False)(config)
    binding = {'state': state, 'diagnosis': diagnosis, 'rows': rows,
               'config': config, 'existing_samples': existing_samples}
    input_path = output / 'action-input.json'
    if input_path.exists():
        if read_json(input_path) != {'sha256': digest(binding)}:
            raise InspectionRequired('BFCL action baseline or inputs changed')
    else:
        write_json(input_path, {'sha256': digest(binding)})
    allowed = {(r['domain'], str(r['task_id'])): r for r in rows if r['split_role'] == 'improve'}
    evidence = sorted(diagnosis.get('evidence', []), key=lambda e: digest([e.get('domain'), e.get('task_id')]))
    samples, selected, action_evidence = [], set(), []
    for evidence_row in evidence:
        key = (evidence_row.get('domain'), str(evidence_row.get('task_id')))
        if key[0] != 'bfcl' or key not in allowed or key in selected:
            continue
        failure = Path(evidence_row.get('episode_dir') or '') / 'outcome.json'
        if not failure.is_file():
            continue
        observed = read_json(failure)
        if observed.get('resolved') is not False or observed.get('error'):
            continue
        if (observed.get('domain'), str(observed.get('task_id'))) != key:
            raise InspectionRequired('BFCL failure identity mismatch')
        selected.add(key)
        parent, parent_decisions, parent_sources = allowed[key], [], []
        # Group by actual observed failure labels; diagnosis prose cannot invent
        # a failure category. Continuations use the previous executed result.
        labels = [label for label in observed.get('failure_labels', []) if label in FAILURE_TYPES]
        failure_sha = file_sha256(failure)
        for index in range(settings['variants_per_task']):
            row = variant(parent, index)
            current_labels = labels
            for attempt in range(settings['max_attempts_per_variant']):
                episode = output / row['task_id'] / f'attempt-{attempt}'
                stage = episode / 'stage'
                # Finish replaying committed work even after a resumed deadline;
                # uncertain dispatches require inspection, never another sample.
                if not (stage / 'request.json').exists() and time.monotonic() >= deadline:
                    return samples
                baseline = existing_samples + samples
                node = 'data.bfcl.initial' if attempt == 0 else 'data.bfcl.after_failure'
                legal = ['student_initial'] if attempt == 0 else ['student_retry', 'teacher_sample']
                if contextual:
                    legal = ['student_retry'] if attempt == 0 else ['student_retry', 'teacher']
                    if attempt:
                        node = ('data.bfcl.after_teacher' if parent_sources[-1] == 'teacher'
                                else 'data.bfcl.after_student')
                decision = decision_router.choose(config, run_root,
                    decision_id='bfcl-repair:' + digest([str(output.resolve()), row, attempt]),
                    node=node,
                    counts={label: 1 for label in current_labels},
                    legal_actions=legal,
                    seed=config['seed'], context={
                        'task': digest(row), 'parent_failure': failure_sha,
                        'parent_task': {'domain': parent['domain'], 'task_id': str(parent['task_id'])},
                        'dependency_group': parent['split_group'], 'variant_index': index,
                        'attempt_index': attempt, 'previous_decision_ids': list(parent_decisions),
                        'source_attempt_kind': 'initial_variant_attempt' if attempt == 0 else 'retry_after_observed_failure',
                        'dedup_baseline_sha256': digest(sorted(content_key(s, cross_split=True) for s in baseline)),
                        'logical_action_unit': 'one_variant_source_selection',
                        'learning_context': learning_context(state, config, baseline,
                            source_history=parent_sources, attempt_index=attempt, domain='bfcl'),
                        'independent_observations_claimed': False})
                teacher = decision['action'] in ('teacher_sample', 'teacher')
                active_state = {**state, 'model': client.DATA_MODEL} if teacher else state
                if teacher:
                    active_state.pop('adapter_path', None)
                active_config = {**config, '_execution_backend': 'teacher' if teacher else 'student',
                                 '_temperature': 0.0, 'seed': config['seed'] + attempt}
                if (stage / 'request.json').exists() and not (stage / 'result.json').exists():
                    decision_router.observe(config, run_root, decision, None,
                        reason='uncertain_dispatch', evidence={'episode': str(episode)})
                    raise IncompleteStageError('Uncertain BFCL action requires inspection: ' + str(episode))
                try:
                    result = run_once(stage, {'row': row, 'state': active_state, 'config': active_config},
                                      lambda: run_episode(row, active_state, active_config, episode))
                except Exception as exc:
                    decision_router.observe(config, run_root, decision, None,
                        reason='execution_interrupted',
                        evidence={'episode': str(episode), 'error_type': type(exc).__name__})
                    raise
                judged = (not result.get('error') and result.get('execution_status') != 'not_started'
                          and not result.get('budget_exhausted') and type(result.get('resolved')) is bool)
                produced, verification_error = [], None
                if judged and result['resolved']:
                    if file_sha256(failure) != failure_sha:
                        raise InspectionRequired('BFCL parent evidence changed during execution')
                    try:
                        produced = [verified_sample(row, parent, failure, episode, current_labels)]
                    except ValueError as exc:
                        verification_error = str(exc)
                fresh, measurement = summarize(produced, [row], baseline,
                    [{**row, 'judgeable': judged, 'admissible': bool(produced)}], complete=judged)
                success = measurement['local_success']
                measurement.update(
                    logical_action_unit='one_variant_source_selection',
                    decision_id=decision['decision_id'], action=decision['action'],
                    parent_task={'domain': parent['domain'], 'task_id': str(parent['task_id'])},
                    variant_task_id=row['task_id'], variant_index=index, attempt_index=attempt,
                    previous_decision_ids=list(parent_decisions), parent_failure_sha256=failure_sha,
                    episode=str(episode), verification_error=verification_error,
                    outcome_sha256=file_sha256(episode / 'outcome.json'))
                # Measurement first: if interrupted before observe, replay must
                # restore the exact same evidence before committing the label.
                record_action(episode / 'source-action.json', decision, measurement)
                if judged:
                    decision_router.record_measurement(config, run_root, decision, 'local', measurement)
                reason = ('source_unjudgeable' if not judged else
                          'new_verified_target_sample' if fresh else
                          'duplicate_only' if produced else 'no_verified_target_sample')
                decision_router.observe(config, run_root, decision, success, reason=reason,
                    evidence={'episode': str(episode), 'measurement_sha256': digest(measurement)})
                if success is False and getattr(decision_router, 'contextual_enabled', lambda c: False)(config):
                    decision_router.record_reward(config, run_root, decision,
                        'source-terminal:' + decision['decision_id'], 0.0,
                        evidence={'reason': 'completed_without_new_verified_content',
                                  'local_measurement_sha256': digest(measurement)})
                action_evidence.append(measurement)
                parent_decisions.append(decision['decision_id'])
                parent_sources.append(decision['action'])
                samples.extend(fresh)
                if not judged:
                    raise InfraError('BFCL action did not produce a judgeable quality result')
                # A valid duplicate terminates this variant; do not buy another
                # attempt just to hunt for novel wording after a correct answer.
                if produced:
                    break
                current_labels = [label for label in result.get('failure_labels', []) if label in FAILURE_TYPES]
        if len(selected) >= settings['max_tasks']:
            break
    write_json(output / 'summary.json', {
        'parents': len(selected), 'verified_samples': len(samples), 'method': VERSION,
        'decision_tree_version': config['fixed1']['decision_tree_version'], 'actions': action_evidence,
        'note': 'One source choice per variant/attempt; shared parent groups are dependent. Local new verified content is not formal gain.'})
    return samples
