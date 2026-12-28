"""One fixed Student answer, then at most two TS-selected solver actions.

Teacher task authorship is not a solver observation. Temporary guidance is
learning-only and every answer, including Teacher answers, uses the same oracle.
"""
import copy
import json
import time
from pathlib import Path

from common import digest, file_sha256, read_json, write_json
from librsi.operators import student_data_routing as decision_router
from learning.action_evidence import learning_context, summarize
from learning.source_provenance import record_action
from infra import InfraError, InspectionRequired
from librsi.operators.dynmeanbo_data import solver_sources
from modeling.generation_failure import data_episode

SOURCES = ('student_retry', 'temporary_harness', 'teacher')
VERSION = 'bfcl-student-first-ts-solvers-diagnostics-v2'


def verified_harness_stage(directory, request, compute):
    """An interrupted temporary helper is a failed attempt, never repurchased."""
    from benchmarks.bfcl_data import verified_stage
    return verified_stage(directory, request, compute, interrupted_result={
        'valid': False, 'error_type': 'InterruptedHarnessGeneration',
        'error': 'Temporary harness interrupted before a durable result; attempt abandoned',
        'output_tokens': 0, 'output_tokens_complete': False,
        'unknown_output_usage_calls': 1, 'redispatched': False})


def temporary_harness(state, row, previous, config, directory, run_root, policy=None):
    """Reuse V4's bounded Student author and policy review, with no extra probe."""
    from operators import harness_rsi
    from operators.harness_v2 import HarnessSessionStrategy, _record_cost
    from operators.harness_candidate_policy import focus_bundle
    from controller.nested_search import CandidateRejected
    from modeling import client
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    labels = previous['result'].get('failure_labels') or ['unresolved_task']
    diagnosis = {'counts': {label: 1 for label in labels}, 'evidence': [{
        'domain': 'bfcl', 'task_id': row['task_id'], 'split_role': 'improve',
        'episode_dir': previous['episode'], 'failure_labels': labels,
        'benchmark_resolved': previous['result']['resolved']}],
        'summary': 'Observed improve task produced no new usable training sample.'}
    if policy is None:
        policy = {'suboperators': list(harness_rsi.SUBOPERATORS),
                  'derive_system': harness_rsi._DERIVE_SYSTEM,
                  'propose_system': harness_rsi._PROPOSE_SYSTEM, 'near_duplicate': True}
    strategy = HarnessSessionStrategy(state, diagnosis, config, 0, [], policy, run_root)
    evidence = focus_bundle(strategy._evidence(diagnosis, []), diagnosis, [], {'bfcl'})
    records = []
    try:
        proposal, records, _ = strategy._student(evidence, diagnosis, [], directory)
        if proposal['suboperator'] == 'verification_update':
            from harness.manager import for_domain
            old = for_domain(read_json(Path(state['harness'])/'artifact.json'), 'bfcl')['verification']
            change = proposal['change']
            updated = change if isinstance(change, bool) else change.get('before_done', old.get('before_done'))
            if bool(updated) == bool(old.get('before_done')):
                raise CandidateRejected('proposal_invalid', {'feedback':
                    'Data solver disables automatic repairs; temporary verification must change the before_done reminder.'})
        candidate, info = harness_rsi.propose(state, diagnosis, directory/'versions',
            directory/'proposal.json', [], policy, precomputed={
                'proposal': proposal, 'records': records,
                'derivation': {'source': 'data_temporary_student_harness',
                    'suboperator': proposal['suboperator'], 'evidence_refs': proposal['evidence_refs'],
                    'rationale': proposal['hypothesis']}}, evidence_bundle=evidence,
            require_mechanism=False)
        if any(candidate.get(k) != v for k, v in state.items() if k != 'harness'):
            raise InspectionRequired('Temporary Data Harness changed protected state')
        return {'valid': True, 'candidate': candidate, 'info': info,
                'output_tokens': _record_cost(records)['completion_tokens'] +
                    int(info.get('policy_review_cost', {}).get('completion_tokens', 0))}
    except (CandidateRejected, harness_rsi.ProposalRejected, client.StructuredGenerationError) as exc:
        return {'valid': False, 'error': str(exc), 'error_type': type(exc).__name__,
                'output_tokens': int(getattr(exc, 'info', {}).get('output_tokens', 0)) +
                    _record_cost(records or getattr(exc, 'records', []))['completion_tokens'] +
                    int(getattr(exc, 'cost', {}).get('completion_tokens', 0))}


def run(state, row, parent, tools, proposal, nonce, failure, author_path,
        config, directory, run_root, existing, *, deadline, harness_policy=None):
    from modeling.client import repetition_failure_scope, ContextTooLongError
    from evaluation.runner import _apply_execution_failure
    path = Path(directory)/'terminal-failure.json'
    binding = digest([state, row, parent, proposal, nonce, config, harness_policy])
    if path.exists():
        saved = read_json(path)
        if saved['binding'] != binding:
            raise InspectionRequired('Generated task failure inputs changed')
        return saved['result']
    try:
        with repetition_failure_scope():
            return _run(state, row, parent, tools, proposal, nonce, failure, author_path,
                        config, directory, run_root, existing, deadline=deadline,
                        harness_policy=harness_policy)
    except ContextTooLongError as exc:
        observed = _apply_execution_failure({'domain': row['domain'], 'task_id': row['task_id'],
            'episode_dir': str(directory), 'detail': {}, 'output_tokens': 0}, exc, config)
        if observed.get('error'):
            raise
        result = {'complete': True, 'samples': [], 'attempts': [], 'source_history': [],
                  'output_tokens': observed['output_tokens'], 'audit_used': False,
                  'scope': 'generated_task', 'task_failure': observed}
        write_json(path, {'binding': binding, 'result': result})
        return result


def _run(state, row, parent, tools, proposal, nonce, failure, author_path,
        config, directory, run_root, existing, *, deadline, harness_policy=None):
    from benchmarks.bfcl_data import verified_stage
    from benchmarks.bfcl_tasks import generated_samples
    from benchmarks.runtime import run_episode
    from modeling import client
    directory = Path(directory)
    if row.get('domain') != 'bfcl' or row.get('split_role') != 'improve':
        raise ValueError('BFCL Data solver requires improve-only tasks')
    retry_count = config['bfcl_only']['generation']['max_solver_retries']
    if type(retry_count) is not int or not 0 <= retry_count <= 2:
        raise ValueError('BFCL permits at most two retries after the initial Student answer')
    initial = copy.deepcopy(state)
    attempts, history, tokens, previous, student_observed = [], [], 0, None, None
    first_failure = None

    def stage_ready(path):
        # An uncertain dispatched call must still fail closed after the deadline.
        return (path/'request.json').exists() or time.monotonic() < deadline

    def result(complete, samples=()):
        if state != initial:
            raise InspectionRequired('Data solver modified the formal state')
        return {'complete': complete, 'samples': list(samples), 'attempts': attempts,
                'source_history': history, 'output_tokens': tokens,
                'max_answer_attempts': 1 + retry_count, 'audit_used': False}

    for index in range(1 + retry_count):
        step = directory/f'attempt-{index}'
        if not stage_ready(step/'answer-stage') and not stage_ready(step/'harness-stage'):
            return result(False)
        decision = None
        if index == 0:
            source = 'student_initial'
        else:
            from benchmarks.bfcl_diagnostics import VERSION as DIAG_VERSION
            diagnosis = previous['result'].get('detail', {}).get('bfcl_diagnosis')
            if (not diagnosis or diagnosis.get('version') != DIAG_VERSION or
                    diagnosis.get('split_role') != 'improve' or
                    diagnosis.get('task_sha256') != digest(row) or
                    diagnosis.get('labels') != previous['result'].get('failure_labels')):
                raise InspectionRequired('BFCL retry missing bound improve diagnosis')
            context = learning_context(initial, config, existing, targets=[row],
                probe={'complete': True, 'raw': [student_observed]},
                source_history=history, attempt_index=index, domain='bfcl')
            context['remaining_budget_fraction'] = (1 + retry_count - index) / (1 + retry_count)
            decision = decision_router.choose(config, run_root,
                decision_id='bfcl-solver:' + digest([str(directory.resolve()), index]),
                node='data.bfcl_solver.after_student.retry.' + str(index) + '.after_' + '_then_'.join(history),
                counts=diagnosis['counts'], legal_actions=solver_sources(config,SOURCES),
                seed=config['seed'], context={'learning_context': context,
                    'role': 'answer_generated_task', 'task_sha256': digest(row),
                    'diagnosis_sha256': digest(diagnosis), 'diagnosis_scope': 'improve',
                    'source_history': list(history), 'max_solver_retries': retry_count})
            source = decision['action']
            if source not in solver_sources(config,SOURCES):
                raise InspectionRequired('BFCL solver selected an illegal source')
            write_json(step/'decision.json', decision)
        candidate = copy.deepcopy(initial)
        helper = None
        if source == 'temporary_harness':
            if not stage_ready(step/'harness-stage'):
                return result(False)
            helper = verified_harness_stage(step/'harness-stage', {
                'state': initial, 'task_sha256': digest(row), 'previous': previous,
                'config': config, 'policy': harness_policy}, lambda: temporary_harness(
                    initial, row, previous, config, step/'harness', run_root, harness_policy))
            tokens += helper['output_tokens']
            if helper['valid']:
                candidate = helper['candidate']
                if {k: v for k, v in candidate.items() if k != 'harness'} != {
                        k: v for k, v in initial.items() if k != 'harness'}:
                    raise InspectionRequired('Temporary Data Harness changed protected state')
        backend = 'teacher' if source == 'teacher' else 'student'
        if backend == 'teacher':
            candidate['model'] = client.DATA_MODEL
            candidate.pop('adapter_path', None)
        produced, outcomes = [], []
        if helper is None or helper['valid']:
            episode = step/'episode'
            if not stage_ready(step/'answer-stage'):
                return result(False)
            receipt = {'version': VERSION, 'source': source, 'backend': backend,
                'attempt_index': index, 'model': candidate['model'],
                'adapter_path': candidate.get('adapter_path'), 'task_sha256': digest(row),
                'harness': str(Path(candidate['harness']).resolve()),
                'harness_sha256': file_sha256(Path(candidate['harness'])/'artifact.json'),
                'decision_id': decision['decision_id'] if decision else None,
                'production_accepted': False}
            receipt_path = step/'solver-receipt.json'
            if receipt_path.exists() and read_json(receipt_path) != receipt:
                raise InspectionRequired('BFCL solver identity changed')
            write_json(receipt_path, receipt)
            execution = {**config, '_execution_backend': backend, '_disable_static_repairs': True,
                '_temperature': config['bfcl_only']['generation']['student_temperature'],
                '_attempt': f'bfcl-solver-{index}', 'seed': config['seed']}
            observed = verified_stage(step/'answer-stage', {'row': row, 'state': candidate,
                'execution': execution, 'solver': receipt},
                lambda: data_episode(run_episode, row, candidate, execution, episode))
            if observed.get('error') or type(observed.get('resolved')) is not bool:
                raise InfraError('BFCL solver execution missing a judgeable result')
            tokens += observed.get('output_tokens', 0)
            previous = {'episode': str(episode), 'result': observed}
            if index == 0 and not observed['resolved']:
                first_failure = {'episode': str(episode), 'result': observed}
            if backend == 'student':
                student_observed = observed
            outcomes = [{**row, 'judgeable': True, 'admissible': observed['resolved']}]
            if observed['resolved']:
                produced = generated_samples(parent, tools, proposal, nonce, failure, episode, author_path,
                                   solver_path=receipt_path, first_failure=first_failure)
        fresh, measurement = summarize(produced, [row], existing, outcomes, complete=True)
        if helper is not None:
            measurement['proposal_valid'] = helper['valid']
        if decision:
            record_action(step/'source-action.json', decision, measurement)
            decision_router.record_measurement(config, run_root, decision, 'local', measurement)
            reason = 'new_verified_solver_sample' if fresh else 'no_new_verified_solver_sample'
            decision_router.observe(config, run_root, decision, bool(fresh), reason=reason,
                evidence={'local_measurement_sha256': digest(measurement)})
            if not fresh:
                decision_router.record_reward(config, run_root, decision, 'source-terminal', 0.0,
                    evidence={'reason': reason, 'local_measurement_sha256': digest(measurement)})
        history.append(source)
        attempts.append({'index': index, 'source': source, 'new_samples': len(fresh),
                         'helper_valid': helper['valid'] if helper else None,
                         'decision_id': decision['decision_id'] if decision else None})
        write_json(step/'result.json', {'attempt': attempts[-1], 'measurement': measurement})
        if fresh:
            return result(True, fresh)
        if previous and previous["result"].get("generation_failure"):
            return result(True)
    return result(True)


def correct(state, row, failed_episode, failed_outcome, config, directory, run_root, existing, *,
            deadline=None, harness_policy=None):
    """Persist a definite context failure for this task, including helper calls."""
    from modeling.client import ContextTooLongError
    from evaluation.runner import _apply_execution_failure
    path = Path(directory)/'terminal-failure.json'
    binding = digest([state, row, str(failed_episode), failed_outcome, config, harness_policy])
    if path.exists():
        saved = read_json(path)
        if saved['binding'] != binding:
            raise InspectionRequired('Correction terminal failure inputs changed')
        return saved['result']
    try:
        from modeling.client import repetition_failure_scope
        with repetition_failure_scope():
            return _correct(state, row, failed_episode, failed_outcome, config, directory,
                            run_root, existing, deadline=deadline, harness_policy=harness_policy)
    except ContextTooLongError as exc:
        observed = _apply_execution_failure({'domain': row['domain'], 'task_id': row['task_id'],
            'episode_dir': str(directory), 'detail': {}, 'output_tokens': 0}, exc, config)
        if observed.get('error'):
            raise
        result = {'complete': True, 'samples': [], 'attempts': [], 'source_history': [],
                  'output_tokens': observed['output_tokens'], 'audit_used': False,
                  'scope': 'parent_correction', 'task_failure': observed}
        write_json(path, {'binding': binding, 'result': result})
        return result


def _correct(state, row, failed_episode, failed_outcome, config, directory, run_root, existing, *,
            deadline=None, harness_policy=None):
    """Correct a real improve failure on the SAME task.

    The improve evaluation already produced the failed first answer. This runs
    only the retry branches (student_retry / temporary_harness / teacher) and
    stores the verified corrected answer paired with that failure.
    """
    from benchmarks.bfcl_data import verified_stage
    from benchmarks.bfcl_diagnostics import VERSION as DIAG_VERSION
    from benchmarks.bfcl_tasks import correction_samples
    from benchmarks.runtime import run_episode
    from modeling import client
    if row.get('domain') != 'bfcl' or row.get('split_role') != 'improve':
        raise ValueError('Correction only accepts improve BFCL rows')
    directory = Path(directory)
    # The persisted sample proof is canonical JSON. Produce the corrected
    # answer from the same canonical row so training admission rebuilds the
    # exact prompt that was used (tool key order must not drift).
    row = json.loads(json.dumps(row, ensure_ascii=False, sort_keys=True))
    retry_count = config['bfcl_only']['generation']['max_solver_retries']
    if type(retry_count) is not int or not 0 <= retry_count <= 2:
        raise ValueError('BFCL permits at most two retries after the initial Student answer')
    initial = copy.deepcopy(state)
    previous = {'episode': str(Path(failed_episode)), 'result': failed_outcome}
    history, attempts, tokens = [], [], 0

    def result(complete, samples=()):
        if state != initial:
            raise InspectionRequired('Correction solver modified the formal state')
        return {'complete': complete, 'samples': list(samples), 'attempts': attempts,
                'source_history': history, 'output_tokens': tokens,
                'max_answer_attempts': retry_count, 'audit_used': False,
                'scope': 'parent_correction'}

    for index in range(1, 1 + retry_count):
        if deadline is not None and time.monotonic() >= deadline:
            return result(False)
        step = directory/f'attempt-{index}'
        diagnosis = previous['result'].get('detail', {}).get('bfcl_diagnosis')
        if diagnosis is None and previous['result'].get('termination'):
            from benchmarks.bfcl_multiturn import is_multiturn
            if is_multiturn(row):
                from benchmarks.bfcl_multiturn_samples import _failure
                bound, _ = _failure(row, previous['episode'])
                if bound != previous['result']:
                    raise InspectionRequired('Correction outcome differs from durable failure')
                labels = bound['failure_labels']
                diagnosis = {'version': DIAG_VERSION, 'split_role': 'improve',
                    'task_sha256': digest(row), 'labels': labels,
                    'counts': {label: 1 for label in labels},
                    'semantics': 'recorded_generation_termination_not_causal_diagnosis'}
                write_json(step/'observed-termination.json', {'diagnosis': diagnosis,
                    'outcome_sha256': file_sha256(Path(previous['episode'])/'outcome.json')})
        if (not diagnosis or diagnosis.get('version') != DIAG_VERSION or
                diagnosis.get('split_role') != 'improve' or
                diagnosis.get('task_sha256') != digest(row) or
                diagnosis.get('labels') != previous['result'].get('failure_labels')):
            raise InspectionRequired('BFCL correction missing bound improve diagnosis')
        context = learning_context(initial, config, existing, targets=[row],
            probe={'complete': True, 'raw': [failed_outcome]}, source_history=history,
            attempt_index=index, domain='bfcl')
        # A migrated checkpoint keeps the original logical decision identity.
        # choose() still verifies all bound request inputs in its durable store.
        decision_path = step/'decision.json'
        decision_id = (read_json(decision_path)['decision_id'] if decision_path.exists()
                       else 'bfcl-correction:' + digest([str(directory.resolve()), index]))
        decision = decision_router.choose(config, run_root,
            decision_id=decision_id,
            node='data.bfcl_solver.correction.retry.' + str(index) + '.after_' + '_then_'.join(history),
            counts=diagnosis['counts'], legal_actions=solver_sources(config,SOURCES), seed=config['seed'],
            context={'learning_context': context, 'role': 'correct_improve_task',
                     'task_sha256': digest(row), 'source_history': list(history),
                     'diagnosis_scope': 'improve'})
        source = decision['action']
        if source not in solver_sources(config,SOURCES):
            raise InspectionRequired('Illegal correction source')
        write_json(step/'decision.json', decision)
        candidate = copy.deepcopy(initial)
        helper = None
        if source == 'temporary_harness':
            helper = verified_harness_stage(step/'harness-stage', {
                'state': initial, 'task_sha256': digest(row), 'previous': previous,
                'config': config, 'policy': harness_policy}, lambda: temporary_harness(
                    initial, row, previous, config, step/'harness', run_root, harness_policy))
            tokens += helper['output_tokens']
            if helper['valid']:
                candidate = helper['candidate']
                if {k:v for k,v in candidate.items() if k != 'harness'} != {
                        k:v for k,v in initial.items() if k != 'harness'}:
                    raise InspectionRequired('Temporary correction changed protected state')
        backend = 'teacher' if source == 'teacher' else 'student'
        if backend == 'teacher':
            candidate['model'] = client.DATA_MODEL
            candidate.pop('adapter_path', None)
        produced, outcomes = [], []
        if helper is None or helper['valid']:
            episode = step/'episode'
            receipt = {'version': VERSION, 'source': source, 'backend': backend,
                'attempt_index': index, 'model': candidate['model'],
                'adapter_path': candidate.get('adapter_path'), 'task_sha256': digest(row),
                'harness': str(Path(candidate['harness']).resolve()),
                'harness_sha256': file_sha256(Path(candidate['harness'])/'artifact.json'),
                'decision_id': decision['decision_id'], 'production_accepted': False,
                'scope': 'parent_correction'}
            receipt_path = step/'solver-receipt.json'
            if receipt_path.exists():
                previous_receipt = read_json(receipt_path)
                comparable = dict(previous_receipt)
                comparable['harness'] = str(Path(comparable['harness']).resolve())
                if comparable != receipt:
                    raise InspectionRequired('Correction solver identity changed')
                receipt = previous_receipt
            write_json(receipt_path, receipt)
            execution = {**config, '_execution_backend': backend, '_disable_static_repairs': True,
                '_temperature': config['bfcl_only']['generation']['student_temperature'],
                '_attempt': f'bfcl-correction-{index}', 'seed': config['seed']}
            observed = verified_stage(step/'answer-stage', {'row': row, 'state': candidate,
                'execution': execution, 'solver': receipt},
                lambda: data_episode(run_episode, row, candidate, execution, episode))
            if observed.get('error') or type(observed.get('resolved')) is not bool:
                raise InfraError('Correction execution missing a judgeable result')
            tokens += observed.get('output_tokens', 0)
            previous = {'episode': str(episode), 'result': observed}
            outcomes = [{**row, 'judgeable': True, 'admissible': observed['resolved']}]
            if observed['resolved']:
                produced = correction_samples(
                    row, failed_episode, failed_outcome, episode, observed, receipt)
        fresh, measurement = summarize(produced, [row], existing, outcomes, complete=True)
        if helper is not None:
            measurement['proposal_valid'] = helper['valid']
        record_action(step/'source-action.json', decision, measurement)
        decision_router.record_measurement(config, run_root, decision, 'local', measurement)
        reason = 'new_verified_correction_sample' if fresh else 'no_new_verified_correction_sample'
        decision_router.observe(config, run_root, decision, bool(fresh), reason=reason,
            evidence={'local_measurement_sha256': digest(measurement)})
        if not fresh:
            decision_router.record_reward(config, run_root, decision, 'source-terminal', 0.0,
                evidence={'reason': reason, 'local_measurement_sha256': digest(measurement)})
        history.append(source)
        attempts.append({'index': index, 'source': source, 'new_samples': len(fresh),
                         'helper_valid': helper['valid'] if helper else None,
                         'decision_id': decision['decision_id']})
        write_json(step/'result.json', {'attempt': attempts[-1], 'measurement': measurement})
        if fresh:
            return result(True, fresh)
        if previous and previous["result"].get("generation_failure"):
            return result(True)
    return result(True)
