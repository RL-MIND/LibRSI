"""Durable final evaluation panels. A failed or interrupted panel is not a score."""
import copy
import threading
from pathlib import Path

from common import digest, paired_episode_seed, write_json
from controller.improver_trial import score_vector
from controller.iteration_audit import REPEAT_IDS
from benchmarks.meta import weighted_score
from benchmarks.robust_gate import assess


def _episode_errors(summary):
    rows = summary.get('results', []) if isinstance(summary, dict) else []
    return [{k: row.get(k) for k in ('domain', 'task_id', 'seed', 'error')}
            for row in rows if isinstance(row, dict) and row.get('error')] if isinstance(rows, list) else []


def run_panels(root, parts, roles, states, config, repeats, identity, evaluate, mapped_pool,
               initial_binding=None):
    root = Path(root)
    report = {'schema_version': 2, 'status': 'running', 'frozen_sha256': identity,
              'results': {}, 'used_for_any_decision': False,
              'note': 'Internal held-out evaluation. No failed/not-started scores or partial means; not official leaderboard scores.'}
    if initial_binding is not None:
        report['initial_state_binding'] = initial_binding
    for role in roles:
        count = len(REPEAT_IDS) if role == 'audit' else repeats
        report['results'][role] = {'status': 'not_started', 'task_count': len(parts[role]),
            'repeats': count, 'mean_scores': {arm: None for arm in states},
            'measurements': [{arm: {'status': 'not_started', 'score': None, 'by_domain': None}
                              for arm in states} for _ in range(count)]}
    lock = threading.RLock()

    def save():
        # Threads only mutate/report while holding this lock. atomic write_json
        # leaves the last fully published snapshot usable after abrupt death.
        write_json(root / 'final-evaluation-progress.json', report)

    def panel(role, index, arm, effective):
        directory = root / 'final-evaluation' / role / str(index) / arm
        rows = parts[role]
        request = {'role': role, 'repeat': index, 'arm': arm,
                   'rows_sha256': digest(rows), 'state_sha256': digest(states[arm]),
                   'config_sha256': digest(effective), 'frozen_sha256': identity}
        with lock:
            report['results'][role]['status'] = 'running'
            report['results'][role]['measurements'][index][arm]['status'] = 'running'
            write_json(directory / 'final-panel-request.json', request)
            save()
        summary = None
        result = None
        try:
            summary = evaluate(rows, copy.deepcopy(states[arm]), effective, directory)
            # Save returned outcomes even for fixture/custom evaluators that do
            # not write their own summary. Never relax identity/seed validation.
            write_json(directory / 'final-panel-summary.json', summary)
            errors = _episode_errors(summary)
            if errors:
                raise ValueError('Final evaluation contains episode execution errors; see episode_errors')
            seeds = {(r['domain'], str(r['task_id'])): paired_episode_seed(r, effective) for r in rows}
            vector = score_vector(summary, rows, seeds)
            score = (weighted_score(rows, vector, config['robust_gate']['source_weights'])
                     if config.get('robust_gate') else sum(vector.values()) / len(vector))
            domains = {}
            for domain in sorted({r['domain'] for r in rows}):
                values = [v for (d, _), v in vector.items() if d == domain]
                domains[domain] = {'resolved': sum(values), 'total': len(values), 'score': sum(values)/len(values)}
            result = {'status': 'complete', 'score': score, 'by_domain': domains}
            return vector
        except BaseException as exc:
            result = {'status': 'failed' if isinstance(exc, Exception) else 'interrupted',
                      'score': None, 'by_domain': None, 'error_type': type(exc).__name__,
                      'error': str(exc), 'episode_errors': _episode_errors(summary)}
            raise
        finally:
            if result is not None:
                with lock:
                    result['receipt'] = str(directory / 'final-panel-result.json')
                    write_json(directory / 'final-panel-result.json', {
                        'request_sha256': digest(request), 'summary_sha256': digest(summary) if summary is not None else None,
                        **result})
                    report['results'][role]['measurements'][index][arm] = result
                    save()

    save()
    interrupted = None
    try:
        for role in roles:
            rows = parts[role]
            result = report['results'][role]
            count = result['repeats']
            votes = {arm: {(r['domain'], str(r['task_id'])): [] for r in rows} for arm in states}
            def measure(index):
                effective = {**config, '_attempt': REPEAT_IDS[index] if role == 'audit' else f'{role}-{index}',
                             '_temperature': config['eval_temperature']}
                order = list(states) if index % 2 == 0 else list(reversed(states))
                return {arm: panel(role, index, arm, effective) for arm in order}
            with mapped_pool(config, root / 'final-evaluation' / role / 'parallel-seeds', count) as mapped:
                repeated = mapped(measure, range(count))
            for vectors in repeated:
                for arm, vector in vectors.items():
                    for key, outcome in vector.items():
                        votes[arm][key].append(outcome)
            result['task_votes'] = [{'domain': r['domain'], 'task_id': str(r['task_id']),
                'votes': {arm: votes[arm][r['domain'], str(r['task_id'])] for arm in states}} for r in rows]
            if 'baseline' in states and config.get('robust_gate'):
                differences = [(sum(votes['final'][r['domain'], str(r['task_id'])])-
                                sum(votes['baseline'][r['domain'], str(r['task_id'])]))/count for r in rows]
                minimums = config['robust_gate'].get('minimum_final_groups', {}).get(
                    role, dict.fromkeys(config['robust_gate']['source_weights'], 2))
                comparison = assess(rows, differences, config['robust_gate'], config['seed'], minimums)
                criterion = ('mean_gain_threshold_met' if comparison.get('decision_mode') in ('weighted_mean', 'positive_mean')
                             else 'stability_criterion_met')
                comparison[criterion] = comparison.pop('accepted')
                comparison['used_for_any_decision'] = False
                result['paired_comparison'] = comparison
            result.update(status='complete', mean_scores={
                arm: sum(m[arm]['score'] for m in result['measurements'])/count for arm in states})
            save()
        report['status'] = 'complete'
    except BaseException as exc:
        report.update(status='failed' if isinstance(exc, Exception) else 'interrupted',
                      error_type=type(exc).__name__, error=str(exc))
        if not isinstance(exc, Exception):
            interrupted = exc
        for result in report['results'].values():
            if result['status'] == 'running':
                result['status'] = report['status']
    finally:
        sealed = report['results']['sealed_test']
        report.update(repeats=sealed['repeats'],
                      measurements=[m['final'] for m in sealed['measurements']],
                      mean_score=sealed['mean_scores']['final'] if report['status'] == 'complete' else None)
        save()
        write_json(root / 'final-evaluation.json', report)
    if interrupted is not None:
        raise interrupted
    return report
