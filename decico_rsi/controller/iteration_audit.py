"""Two-seed baseline/iteration audit, isolated from every learning decision."""
import copy
import time
from pathlib import Path

from common import digest, file_sha256, read_json, read_jsonl, write_json
from controller.call_meter import CallMeter, activate
from controller.reporting import selection_metrics
from controller.stage_journal import run_once
from controller.state_assets import fingerprint
from infra import InspectionRequired

REPEAT_IDS = tuple(f'iteration-audit-{i}' for i in range(2))


def enabled(config):
    value = config.get('iteration_audit', False)
    if type(value) is not bool:
        raise ValueError('iteration_audit must be a boolean')
    return value and config.get('operator_assistance', {}).get('execution_role') != 'rule_trial'


def _curve(output):
    """Human-facing curve; no controller or proposal code reads this file."""
    generation = output.parent
    campaign = generation.parent.parent
    recursive = (generation.parent.name == 'generations'
                 and (campaign / 'recursive-plan.json').is_file())
    root = campaign if recursive else output
    prefix = 'generations/*/run/' if recursive else ''

    def record(path):
        if read_json(path.with_name('request.json')).get('result_sha256') != file_sha256(path):
            raise InspectionRequired('Iteration audit report changed at ' + str(path))
        report = read_json(path)
        return {k: report[k] for k in (
            'iteration', 'iteration_number', 'status', 'score', 'score_aggregation',
            'metrics', 'by_domain', 'state_sha256', 'repeats')} | {'report': str(path.resolve())}

    baselines = [record(p) for p in root.glob(prefix + 'baseline-audit/result.json')]
    if len(baselines) > 1:
        raise InspectionRequired('Multiple campaign baseline audits')
    baseline = baselines[0] if baselines else None
    records = sorted((record(p) for p in root.glob(prefix + 'iteration-audit/*/result.json')),
                     key=lambda r: r['iteration'])
    for index, current in enumerate(records):
        previous = records[index - 1] if index else baseline
        delta = (current['score'] - previous['score'] if previous is not None
                 and previous['iteration'] + 1 == current['iteration']
                 and previous['score'] is not None and current['score'] is not None else None)
        current['delta_from_previous_iteration'] = delta if index else None
        current['delta_from_baseline'] = (
            current['score'] - baseline['score'] if baseline is not None
            and baseline['score'] is not None and current['score'] is not None else None)
        current['delta_from_previous_observation'] = delta
    write_json(root / 'audit-curve.json', {
        'schema_version': 2, 'split': 'audit', 'repeats_per_iteration': len(REPEAT_IDS),
        'used_for_any_decision': False, 'baseline': baseline, 'iterations': records})


def _measurement(rows, state, effective, directory, evaluate):
    """Persist each seed separately, including failures, so resume cannot reroll it."""
    try:
        summary = evaluate(rows, copy.deepcopy(state), effective, directory / 'evaluation')
        metrics = selection_metrics(summary, effective, rows)
        if not metrics['complete_coverage'] or any(r.get('error') for r in summary['results']):
            raise RuntimeError('Incomplete audit evaluation; no comparable score')
        by_domain = {}
        for result in summary['results']:
            slot = by_domain.setdefault(result['domain'], {'resolved': 0, 'total': 0})
            slot['resolved'] += int(bool(result['resolved']))
            slot['total'] += 1
        for slot in by_domain.values():
            slot['score'] = slot['resolved'] / slot['total']
        from librsi.operator_v1.protocol import enabled as operator_v1_enabled
        score = (metrics['source_balanced_group_score'] if
                 (effective.get('robust_gate') or {}).get('source_weights') and not operator_v1_enabled(effective)
                 else metrics['micro_task_score'])
        if score is None:
            raise RuntimeError('Audit score unavailable; no comparable score')
        return {'status': 'complete', 'score': score, 'metrics': metrics, 'by_domain': by_domain}
    except InspectionRequired:
        raise
    except Exception as exc:
        return {'status': 'failed', 'score': None, 'metrics': None, 'by_domain': None,
                'error_type': type(exc).__name__, 'error': str(exc)}


def _average(reports):
    metrics = copy.deepcopy(reports[0]['metrics'])
    for key in ('micro_task_score', 'source_balanced_group_score'):
        values = [r['metrics'][key] for r in reports]
        metrics[key] = sum(values) / len(values) if all(v is not None for v in values) else None
    metrics['group_scores_by_source'] = {
        source: sum(r['metrics']['group_scores_by_source'][source] for r in reports) / len(reports)
        for source in metrics['group_scores_by_source']}
    metrics['interpretation'] = (f'Arithmetic mean of {len(reports)} complete seeded audit evaluations; '
                                 'task/group counts are per seed. Never used for acceptance.')
    by_domain = {}
    for domain in reports[0]['by_domain']:
        slots = [r['by_domain'][domain] for r in reports]
        by_domain[domain] = {'resolved': sum(s['resolved'] for s in slots),
                             'total': sum(s['total'] for s in slots),
                             'score': sum(s['score'] for s in slots) / len(slots)}
    return {'status': 'complete', 'score': sum(r['score'] for r in reports) / len(reports),
            'metrics': metrics, 'by_domain': by_domain}


def observe_baseline(config, output, state, evaluate):
    return observe(config, output, {'iteration': -1, 'state': state}, evaluate)


def observe(config, output, committed, evaluate):
    if not enabled(config):
        return None
    output = Path(output)
    iteration = committed['iteration']
    state = copy.deepcopy(committed['state'])
    rows = read_jsonl(Path(config['data']) / 'audit.jsonl')
    if not rows or any(r.get('split_role') != 'audit' for r in rows):
        raise InspectionRequired('Iteration audit requires the complete audit partition')
    directory = (output / 'baseline-audit' if iteration == -1
                 else output / 'iteration-audit' / f'{iteration:03d}')
    # Retain the exact seed set of started/completed measurements on resume.
    repeat_ids = REPEAT_IDS
    journal = directory / 'request.json'
    if journal.exists():
        recorded = tuple(read_json(journal)['request']['repeat_ids'])
        if recorded not in (tuple(f'iteration-audit-{i}' for i in range(3)), REPEAT_IDS):
            raise InspectionRequired('Unexpected recorded audit seeds')
        repeat_ids = recorded
    effective = {**copy.deepcopy(config), '_temperature': config.get('eval_temperature', 0.0)}
    request = {'schema_version': 2, 'iteration': iteration, 'state': state,
               'state_assets': fingerprint(state), 'repeat_ids': repeat_ids,
               'rows_sha256': digest(rows), 'config_sha256': digest(effective)}

    def compute():
        started = time.monotonic()
        report = {'schema_version': 2, 'kind': 'baseline' if iteration == -1 else 'iteration',
                  'iteration': iteration, 'iteration_number': iteration + 1,
                  'split': 'audit', 'task_count': len(rows), 'repeats': len(repeat_ids),
                  'state_sha256': digest(state), 'state_assets': request['state_assets'],
                  'used_for_any_decision': False, 'score': None, 'metrics': None, 'by_domain': None,
                  'score_aggregation': 'source_balanced_group_mean' if (config.get('robust_gate') or {}).get(
                      'source_weights') else 'micro_task_mean'}
        meter = CallMeter(directory / 'calls.json', None)
        repeats = []
        try:
            # Independent meter; neither baseline nor iteration audits enter rewards/budgets.
            with activate(meter), meter.phase('execution'):
                def measure(repeat_id):
                    repeat_dir = directory / repeat_id
                    seeded = {**effective, '_attempt': repeat_id}
                    result = run_once(repeat_dir, {**request, 'repeat_id': repeat_id},
                                      lambda: _measurement(rows, state, seeded, repeat_dir, evaluate))
                    return {**result, 'repeat_id': repeat_id}
                from controller.parallel_seeds import seed_pool
                with seed_pool(config, directory / 'parallel-seeds', len(repeat_ids)) as mapped:
                    repeats = mapped(measure, repeat_ids)
            report['repeat_results'] = repeats
            if all(r['status'] == 'complete' for r in repeats):
                report.update(_average(repeats))
            else:
                report.update(status='failed', error='At least one audit seed failed; no partial mean')
        finally:
            from controller.experiment_costs import execution_cost, safe_report
            safe_report(directory / 'cost-summary.json', lambda: execution_cost(directory))
        report['seconds'] = time.monotonic() - started
        return report

    report = run_once(directory, request, compute)
    _curve(output)
    label = 'Baseline' if iteration == -1 else f'Iteration {iteration + 1}'
    print(f"{label} audit ({len(repeat_ids)} seeds): {report['status']}; score={report['score']}", flush=True)
    return report
