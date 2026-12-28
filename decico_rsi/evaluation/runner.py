"""BFCL batch evaluation with paired seeds, service routing and durable receipts."""
import concurrent.futures as futures
import json
import os
import threading
import time
import traceback
from collections import Counter
from pathlib import Path

os.environ.setdefault('OPENAI_API_KEY', 'decico-rsi-local')

from common import AGENT_API_BASE, BASE_MODEL_NAME, digest, read_json, write_json
from infra import InfraError, InspectionRequired
from harness.runtime_checks import HarnessValidationRejected
from controller.nested_search import BudgetExhausted
from modeling import client as model_client
class AgentTimeoutError(TimeoutError):
    pass
from evaluation.execution_diagnostics import execution_symptom

def episode_seed(row, config):
    """Shared seed derivation for successful executions and terminal failures."""
    from common import paired_episode_seed
    return paired_episode_seed(row, config)


def _execution_failure_kind(exc):
    # Only the typed client exception or the adapter's explicit marker counts.
    # Never classify arbitrary service/transport error messages by substring.
    if isinstance(exc, model_client.EpisodeTerminationError):
        return exc.kind
    if (isinstance(exc, model_client.ContextTooLongError)
            and exc.details.get('reason') == 'repetition_repair_exhausted'):
        return 'generation_repetition'
    if isinstance(exc, model_client.ContextTooLongError) or (
            isinstance(exc, AgentTimeoutError) and str(exc).startswith('context_overflow:')):
        return 'context_overflow'
    return 'task_timeout'


def _apply_execution_failure(result, exc, config):
    """Identical terminal semantics for caught and propagated episode failures."""
    kind = _execution_failure_kind(exc)
    failure = {'type': kind, 'message': str(exc)[:400]}
    policy_key = 'context_overflow_policy' if kind == 'context_overflow' else 'episode_failure_policy'
    policy = config.get(policy_key, 'invalid_comparison')
    if policy not in ('invalid_comparison', 'task_failure'):
        raise ValueError('Unknown ' + policy_key)
    # Exhausting the agent's tool-loop recovery is an observed task failure,
    # including in campaigns created before episode_failure_policy existed.
    if kind in ('tool_loop_exhausted', 'malformed_tool_recovery', 'unconfirmed_tool_repeat',
                'episode_time_budget', 'episode_output_budget'):
        policy = 'task_failure'
    result.update(resolved=False, det_reward=0.0, failure_labels=[kind])
    if policy == 'task_failure':
        if not config.get('serving_requirements'):
            raise ValueError('Scored context termination requires a sealed serving profile')
        result.pop('error', None)
        result.setdefault('detail', {}).pop('execution_error', None)
        result['termination'] = {
            **failure, 'scope': 'agent_context_budget' if kind == 'context_overflow' else 'episode_budget',
            'serving_profile': config['serving_requirements'],
            'scoring_policy': 'task_failure',
            'details': getattr(exc, 'details', {})}
        result['failure_labels'].append('unresolved_task')
        events_path = Path(result['episode_dir']) / 'events.jsonl'
        if events_path.exists():
            events = [json.loads(line) for line in events_path.read_text().splitlines() if line.strip()]
            result['output_tokens'] = sum(
                int((event.get('usage') or {}).get('completion_tokens') or 0)
                for event in events
                if event.get('type') in ('generation', 'harness_reply_review', 'harness_runtime_check', 'context_overflow'))
            accounting = 'audited generations before termination'
        else:
            accounting = 'episode counter; event log unavailable'
            partial = Path(result['episode_dir']) / 'partial-trajectory.json'
            if partial.exists():
                result['output_tokens'] = int(read_json(partial).get('output_tokens', 0))
                accounting = 'persisted partial trajectory plus terminated completion'
            result['output_tokens'] = result.get('output_tokens', 0) + int(
                (getattr(exc, 'details', {}).get('usage') or {}).get('completion_tokens') or 0)
        result['termination']['token_accounting'] = accounting
        if kind in ('episode_time_budget', 'episode_output_budget'):
            # A cancelled stream has no final usage; retain the known lower
            # bound without presenting missing usage as a measured zero.
            partial = Path(result['episode_dir']) / 'partial-trajectory.json'
            prior = read_json(partial) if partial.exists() else {}
            unknown = prior.get('unknown_output_usage_calls', 0)
            unknown += int(bool(getattr(exc, 'details', {}).get('trace')))
            result['unknown_output_usage_calls'] = unknown
            result['output_tokens_complete'] = prior.get('output_tokens_complete', True) and unknown == 0
            budget = getattr(exc, 'details', {}).get('budget', {})
            result['seconds'] = budget.get('elapsed_seconds', 0.0)
    else:
        result['error'] = failure
        result.setdefault('detail', {})['execution_error'] = failure
    if execution_symptom(result):
        result['detail']['execution_symptom'] = execution_symptom(result)
    return result


def run_episode(row, state, config, episode_dir):
    if row.get('domain') != 'bfcl' or row.get('benchmark') != 'bfcl':
        raise ValueError('This release executes BFCL only')
    if config.get('_execution_backend') == 'teacher' and row.get('split_role') != 'improve':
        raise ValueError('Teacher may only see improve tasks')
    from benchmarks.runtime import run_episode as static_episode
    return static_episode(row, state, config, episode_dir)


def _budget_exhausted_result(row, state, config, episode_dir):
    """Explicit missing execution; never present it as a benchmark failure."""
    failure = {'type': 'budget_exhausted', 'message': 'Data preparation deadline reached before episode dispatch'}
    result = {'task_id': str(row['task_id']), 'domain': row['domain'],
              'resolved': False, 'det_reward': None, 'failure_labels': [],
              'execution_status': 'not_started', 'error': failure,
              'detail': {'execution_error': failure},
              'seed': episode_seed(row, config), 'episode_dir': str(episode_dir),
              'execution_backend': config.get('_execution_backend', 'student'),
              'execution_model': state['model'], 'output_tokens': 0, 'seconds': 0.0}
    if config.get('_attempt') is not None:
        result['attempt'] = config['_attempt']
    write_json(Path(episode_dir) / 'outcome.json', result)
    return result


def _dispatch_episode(row, state, config, episode_dir):
    """Retry only confirmed time-budget terminations, with durable evidence."""
    retries = config.get('evaluation_timeout_retries', 1)
    if type(retries) is not int or not 0 <= retries <= 2:
        raise ValueError('evaluation_timeout_retries must be between 0 and 2')
    attempts = []
    for index in range(retries + 1):
        directory = Path(episode_dir) / ('execution-%02d' % index)
        directory.mkdir(parents=True, exist_ok=True)
        try:
            result = _dispatch_episode_once(row, state, config, directory)
        except (AgentTimeoutError, model_client.ContextTooLongError) as exc:
            exc.episode_dir = str(directory)
            raise
        except model_client.EpisodeTerminationError as exc:
            attempts.append({'attempt': index, 'kind': exc.kind, 'details': dict(exc.details)})
            write_json(directory / 'timeout-attempts.json', attempts)
            # The client raises this only after closing the stream and verifying
            # server cancellation, or before sending a request. Ambiguous server
            # failures propagate as infrastructure errors and are never retried here.
            if exc.kind == 'episode_time_budget' and index < retries:
                continue
            exc.details['retry_episode_dir'] = str(directory)
            exc.details['execution_attempts'] = attempts
            raise
        write_json(directory / 'timeout-attempts.json', attempts)
        return result


def _dispatch_episode_once(row, state, config, episode_dir):
    """Check the deadline when a worker starts, not when its future is queued."""
    deadline = config.get('_data_preparation_deadline')
    if deadline is not None:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return _budget_exhausted_result(row, state, config, episode_dir)
        timeout = config.get('task_timeout')
        config = {**config, 'task_timeout': remaining if timeout is None else min(timeout, remaining)}
    from modeling.episode_budget import episode_budget, remaining, BudgetExceeded
    # Created inside each executor worker: ContextVars do not cross queued
    # futures. All model turns, repairs and tool steps share one episode budget.
    with episode_budget(config.get('evaluation_episode_budget', {'seconds': 600, 'output_chars': 65536})):
        try:
            remaining()
            result = run_episode(row, state, config, episode_dir)
            remaining()
            return result
        except BudgetExceeded as exc:
            # No active HTTP stream here; the client's streaming path separately
            # closes and confirms cancellation before raising typed termination.
            raise model_client.EpisodeTerminationError(str(exc), exc.kind,
                {'budget': exc.signal}) from exc


def _evaluate_batch(rows, state, config, output, task_records=None):
    from modeling.elastic_gpu_pool import evaluation as elastic_evaluation
    with elastic_evaluation(config, state):
        return _evaluate_batch_inner(rows, state, config, output, task_records)


def _evaluate_batch_inner(rows, state, config, output, task_records=None):
    """Paired-comparable evaluation of a task set. Raises on infra failure."""
    from learning.scope import assert_domains
    assert_domains(rows, config)
    for key in ('context_overflow_policy', 'episode_failure_policy'):
        policy = config.get(key, 'invalid_comparison')
        if policy not in ('invalid_comparison', 'task_failure'):
            raise ValueError('Unknown ' + key)
        if policy == 'task_failure' and not config.get('serving_requirements'):
            raise ValueError('Scored episode termination requires a sealed serving profile')
    # Capacity is part of the task budget: recheck it on each evaluation,
    # including meta/final evaluation outside the main improvement loop.
    if config.get('serving_requirements'):
        model_client.verify_serving_profile(config['serving_requirements'])
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    # Every evaluation entry point: make sure the state's model is served,
    # reloading a candidate adapter if a vLLM restart dropped it.
    if config.get('_execution_backend', 'student') == 'teacher':
        if any(row.get('split_role') != 'improve' for row in rows):
            raise ValueError('Teacher cannot execute evaluation partitions')
        model_client.assert_teacher_served(state['model'])
    else:
        model_client.ensure_served(state['model'], state.get('adapter_path'))
    workers = int(config.get('workers', 8))
    results = [task_records.get(row) if task_records is not None else None for row in rows]
    errors = []
    budget_errors = []
    with futures.ThreadPoolExecutor(max_workers=workers) as pool:
        pending = {pool.submit(_dispatch_episode, row, state, config,
                               output / f'{row["domain"]}--{row["task_id"]}'): i
                   for i, row in enumerate(rows) if results[i] is None}
        for fut in futures.as_completed(pending):
            i = pending[fut]
            try:
                results[i] = fut.result()
                if task_records is not None:
                    task_records.commit(rows[i], results[i])
            except futures.CancelledError:
                continue
            except InspectionRequired:
                for queued in pending:
                    queued.cancel()
                raise
            except BudgetExhausted as exc:
                budget_errors.append({'task_id': rows[i]['task_id'], 'error': str(exc)})
                for queued in pending:
                    queued.cancel()
            except (AgentTimeoutError, model_client.ContextTooLongError,
                    model_client.EpisodeTerminationError) as exc:
                kind = _execution_failure_kind(exc)
                row = rows[i]
                episode_dir = output / f"{row['domain']}--{row['task_id']}"
                episode_dir = Path(getattr(exc, 'episode_dir', episode_dir))
                if isinstance(exc, model_client.EpisodeTerminationError):
                    episode_dir = Path(exc.details.get('retry_episode_dir', episode_dir))
                results[i] = {'task_id': str(row['task_id']), 'domain': row['domain'],
                              'resolved': False, 'det_reward': 0.0, 'detail': {},
                              'failure_labels': [kind],
                              'error': {'type': kind, 'message': str(exc)[:400]},
                              'seed': episode_seed(row, config),
                              'episode_dir': str(episode_dir),
                              'execution_backend': config.get('_execution_backend', 'student'),
                              'execution_model': state['model'],
                              'split_role': row.get('split_role'),
                              'output_tokens': 0}
                _apply_execution_failure(results[i], exc, config)
                if config.get('_attempt') is not None:
                    results[i]['attempt'] = config['_attempt']
                write_json(episode_dir / 'outcome.json', results[i])
                if task_records is not None:
                    task_records.commit(row, results[i])
            except HarnessValidationRejected as exc:
                row = rows[i]
                episode_dir = output / f"{row['domain']}--{row['task_id']}"
                results[i] = {'task_id':str(row['task_id']), 'domain':row['domain'],
                    'resolved':False, 'det_reward':0.0, 'failure_labels':['unresolved_task'],
                    'detail':{'harness_guard_rejection':exc.problems},
                    'seed':episode_seed(row,config), 'episode_dir':str(episode_dir),
                    'execution_backend':config.get('_execution_backend','student'),
                    'execution_model':state['model'], 'output_tokens':exc.output_tokens}
                if config.get('_attempt') is not None:results[i]['attempt']=config['_attempt']
                write_json(episode_dir/'outcome.json',results[i])
                if task_records is not None:task_records.commit(row,results[i])
            except Exception as exc:  # infrastructure failure: never scored
                errors.append({'task_id': rows[i]['task_id'], 'domain': rows[i]['domain'],
                               'error': repr(exc)[:500], 'error_type': type(exc).__name__,
                               'failed_at': time.time(), 'traceback': traceback.format_exc()})
    if budget_errors:
        write_json(output / 'budget-exhausted.json', {
            'errors': budget_errors, 'other_errors': errors,
            'completed_results': [r for r in results if r is not None],
            'complete': False, 'quality_verdict': None})
        raise BudgetExhausted('Evaluation stopped by session budget; no quality verdict')
    if errors:
        write_json(output / 'infra-errors.json', errors)
        # InfraError (not RuntimeError): the rsi_loop retries/pauses instead of
        # booking a bandit-punishable invalid_candidate (修改A1).
        raise InfraError(f'evaluation incomplete: {len(errors)} infra errors')
    scored = [r for r in results if r.get('execution_status') != 'not_started']
    not_started = len(results) - len(scored)
    timeouts = [r for r in scored if (execution_symptom(r) or {}).get('type') == 'task_timeout']
    score = sum(1 for r in scored if r['resolved']) / max(1, len(scored))
    summary = {'score': score, 'resolved': sum(r['resolved'] for r in scored),
               'total': len(scored), 'requested_total': len(results),
               'not_started': not_started, 'complete': not not_started, 'results': results,
               'output_tokens': sum(r.get('output_tokens', 0) for r in scored),
               'by_domain': _by_domain(scored),
               'timeouts': len(timeouts),
               'timeout_rate': len(timeouts) / max(1, len(scored)),
               'timeout_cause': 'undetermined; execution symptom only'}
    summary['termination_counts'] = dict(Counter(
        r['termination']['type'] for r in scored if r.get('termination')))
    summary['execution_error_counts'] = dict(Counter(
        r['error']['type'] for r in results if r.get('error')))
    summary['scoring_denominator'] = 'all_executed_tasks_including_terminal_failures'
    if not_started or (config.get('_data_preparation_deadline') is not None
                       and time.monotonic() >= config['_data_preparation_deadline']):
        summary['budget_exhausted'] = True
    if not_started:
        summary['score_scope'] = 'executed_tasks_only; incomplete batch is not a comparable evaluation'
    summary['monetary_cost_observation'] = {'unknown_monetary_cost': None,
        'controller_cost_units_affected': False, 'note': 'Local model dollar prices are not configured'}
    write_json(output / 'summary.json', summary)
    return summary


def _by_domain(results):
    out = {}
    for r in results:
        slot = out.setdefault(r['domain'], {'resolved': 0, 'total': 0, 'timeouts': 0})
        slot['total'] += 1
        slot['resolved'] += int(r['resolved'])
        slot['timeouts'] += int((execution_symptom(r) or {}).get('type') == 'task_timeout')
    for slot in out.values():
        slot['score'] = slot['resolved'] / max(1, slot['total'])
        slot['timeout_rate'] = slot['timeouts'] / max(1, slot['total'])
    return out


def evaluate(rows, state, config, output):
    from controller.parallel_seeds import routed_evaluation
    routed = routed_evaluation(rows, state, config, output)
    if routed is not None:
        return routed
    from controller.evaluation_records import recorded_evaluation
    def restore_serving_state():
        # Cached task outcomes are reusable, but a restarted vLLM process may
        # have forgotten this adapter. Later diagnosis/proposal calls need it.
        if config.get('serving_requirements'):
            model_client.verify_serving_profile(config['serving_requirements'])
        if config.get('_execution_backend', 'student') == 'teacher':
            model_client.assert_teacher_served(state['model'])
        else:
            model_client.ensure_served(state['model'], state.get('adapter_path'))
    return recorded_evaluation(rows, state, config, output, _evaluate_batch,
                               on_reuse=restore_serving_state, task_cache=True)
