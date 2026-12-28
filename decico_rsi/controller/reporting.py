"""Explicit score denominators and preparation receipts; never gate decisions."""
from collections import defaultdict
from pathlib import Path

from common import digest, read_json
from benchmarks.robust_gate import source


def primary_selection_score(summary, config, rows):
    metrics = selection_metrics(summary, config, rows)
    if (config.get('robust_gate') or {}).get('source_weights'):
        return metrics['source_balanced_group_score']
    return metrics['micro_task_score']


def selection_metrics(summary, config, rows):
    results = summary.get('results', [])
    weights = (config.get('robust_gate') or {}).get('source_weights') or {}
    row_map = {(r['domain'], str(r['task_id'])): r for r in rows}
    groups = defaultdict(lambda: defaultdict(list))
    domains = defaultdict(list)
    for result in results:
        key = (result['domain'], str(result['task_id']))
        row = row_map.get(key, result)
        value = int(bool(result['resolved']))
        domains[result['domain']].append(value)
        groups[source(row, weights)][row.get('split_group', digest(key))].append(value)
    by_source = {s: sum(sum(v) / len(v) for v in g.values()) / len(g)
                 for s, g in groups.items()}
    complete = bool(results) and summary.get('complete', True) and (
        len(results) == len(row_map) and
        {(r['domain'], str(r['task_id'])) for r in results} == set(row_map))
    weighted = (sum(weights[s] * by_source[s] for s in weights)
                if weights and complete and set(weights) == set(groups) else None)
    return {'micro_task_score': summary.get('score'),
            'source_balanced_group_score': weighted,
            'source_weights': weights, 'group_scores_by_source': by_source,
            'groups_per_source': {s: len(g) for s, g in groups.items()},
            'tasks_per_domain': {d: len(v) for d, v in domains.items()},
            'complete_coverage': complete,
            'interpretation': 'Single evaluation descriptive scores; acceptance requires the paired gate. '
                              'Weighted score is null if configured sources or task coverage are incomplete.'}


def preparation_report(directory):
    """Aggregate every completed cycle, also when preparation raised/deferred.

    Read only this iteration's receipts. Task rejection totals and generation
    attempt failures are different counts; truncated rejection examples are
    never used in place of a supplied total.
    """
    directory = Path(directory)
    report = {'cycles': [], 'synth_tasks_rejected': 0,
              'synthesis_attempts_failed': 0, 'harness_proposals_rejected': 0}
    for cycle in sorted(directory.glob('cycle-*')):
        entry = {'cycle': cycle.name}
        path = cycle / 'synthesis/synthesis.json'
        if path.is_file():
            info = read_json(path)
            validation = info.get('validation') or {}
            entry.update(accepted_tasks=validation.get('accepted', 0),
                         rejected_tasks=validation.get('rejected_total',
                                                       len(validation.get('rejected') or [])),
                         failed_attempts=info.get('failed_attempts', 0))
            report['synth_tasks_rejected'] += entry['rejected_tasks']
            report['synthesis_attempts_failed'] += entry['failed_attempts']
        # Each rejected proposal has its own receipt; histories contain older
        # cycles too, so counting history entries would double-count them.
        rejected = list((cycle / 'assistance').glob('candidate-*-failure.json'))
        entry['harness_proposals_rejected'] = len(rejected)
        report['harness_proposals_rejected'] += len(rejected)
        report['cycles'].append(entry)
    readiness = directory / 'readiness.json'
    if readiness.is_file():
        report['readiness'] = read_json(readiness)
    budget = directory / 'budget-exhausted.json'
    if budget.is_file():
        report['budget'] = read_json(budget)
    return report
