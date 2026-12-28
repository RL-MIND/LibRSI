"""Execution symptoms and measured timings, without inferring a root cause."""
import json
from pathlib import Path


def execution_symptom(result):
    detail = result.get('detail') or {}
    error = result.get('error') or detail.get('execution_error') or {}
    termination = detail.get('termination_reason')
    if error.get('type') == 'budget_exhausted' or result.get('execution_status') == 'not_started':
        return {'type': 'budget_exhausted', 'scope': 'data_preparation_budget',
                'cause': 'budget_exhausted_before_dispatch'}
    if (termination == 'timeout' or error.get('type') == 'task_timeout'
            or 'task_timeout' in (result.get('failure_labels') or [])):
        return {'type': 'task_timeout',
                'scope': 'episode_wall_clock' if termination == 'timeout' else 'request_or_episode',
                'cause': 'undetermined',
                'attribution': 'May include service latency, simulator/tool time, or agent behavior; no cause established.'}
    return None


def behavioral_labels(result):
    """A timeout alone is not an observed behavioral failure.

    Preserve independent, concrete behavioral evidence even when the trajectory
    also timed out. In particular, retain evidenced communication contradictions
    currently represented by unresolved_task, but remove its generic fallback.
    """
    from strategies.model_policy import FAILURE_TYPES
    labels = set(result.get('failure_labels') or []) & set(FAILURE_TYPES)
    if execution_symptom(result):
        labels.discard('unresolved_task')
        labels.update(e['failure_type'] for e in
                      (result.get('detail') or {}).get('failure_evidence', [])
                      if e.get('failure_type') in FAILURE_TYPES)
    return sorted(labels)


def episode_timing(events_path, sim, *, elapsed, simulation_seconds, evaluation_seconds,
                   task_timeout):
    """Use existing agent audit timings and optional upstream simulator timings.

    Agent turn latency includes corrective requests; it is not GPU decode time.
    Missing timings stay null. Unaccounted wall time is never named queue time.
    """
    events_path = Path(events_path)
    events = []
    invalid = 0
    if events_path.exists():
        for line in events_path.read_text().splitlines():
            if not line.strip():
                continue
            try:
                event = json.loads(line)
                if isinstance(event, dict):
                    events.append(event)
                else:
                    invalid += 1
            except ValueError:
                invalid += 1
    generation = [e for e in events if e.get('type') == 'generation']
    latencies = [float(e['latency_ms']) / 1000 for e in generation
                 if isinstance(e.get('latency_ms'), (int, float)) and e['latency_ms'] >= 0]
    messages = (sim or {}).get('messages') or []
    user_turns = [m for m in messages if m.get('role') == 'user']
    user_times = [float(m['generation_time_seconds']) for m in user_turns
                  if isinstance(m.get('generation_time_seconds'), (int, float))
                  and m['generation_time_seconds'] >= 0]
    agent_seconds = round(sum(latencies), 3) if latencies else None
    user_seconds = round(sum(user_times), 3) if user_times else None
    return {
        'elapsed_seconds': round(elapsed, 3),
        'simulation_seconds': round(simulation_seconds, 3),
        'evaluation_seconds': round(evaluation_seconds, 3),
        'task_timeout_seconds': task_timeout,
        'agent_completed_requests': sum(e.get('type') in ('generation', 'harness_reply_review') for e in events),
        'agent_timed_turns': len(latencies),
        'agent_turn_seconds': agent_seconds,
        'agent_max_turn_seconds': round(max(latencies), 3) if latencies else None,
        'user_timed_turns': len(user_times),
        'user_generation_seconds': user_seconds,
        'unattributed_simulation_seconds': round(max(0., simulation_seconds - sum(latencies) - sum(user_times)), 3),
        'invalid_audit_lines': invalid,
        'scope': 'Wall times; agent turns may include corrective calls. Unattributed time includes unavailable timings, tools, setup, and other work. Queue/decode split is unavailable.',
    }
