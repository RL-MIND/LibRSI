"""Descriptive comparison metrics; selection frequency is not causal quality."""
import json
from pathlib import Path
from librsi.experiment_timing import read_runtime


def summarize(run):
    run = Path(run)
    history = json.loads((run / 'history.json').read_text(encoding='utf-8'))
    spec = json.loads((run / 'components.json').read_text(encoding='utf-8'))
    rows = {}
    for kind, component in spec['operators'].items():
        selected = [r for r in history if r['operator'] == kind]
        opportunities = 0
        for record in history:
            path = run / 'iterations' / f'{record["iteration"]:03d}' / 'operator-feasibility.json'
            if path.exists():
                opportunities += bool(json.loads(path.read_text(encoding='utf-8')).get(kind, {}).get('available'))
        measured = []
        adopted = []
        for record in selected:
            if record.get('gate'):
                # Same paired multi-repeat formal statistic used by DeciCo credit.
                gate = record['gate']
                gain = gate.get('delta')
                if gain is not None:
                    measured.append(gain)
                    adopted.append(gain if record['accepted'] else 0.)
        rows[kind] = {'implementation': component, 'available_iterations': opportunities,
            'selected': len(selected), 'accepted': sum(r['accepted'] for r in selected),
            'formal_comparisons': len(measured), 'measured_candidate_gains': measured,
            'adopted_gain_sum': sum(adopted),
            'elapsed_seconds': sum(r.get('seconds', 0) for r in selected)}
    return {'effective_runtime': read_runtime(run), 'composition': spec, 'iterations': len(history), 'operators': rows,
            'interpretation': 'Descriptive within-run statistics, not causal attribution. Compare matched seeds, tasks and budgets.',
            'cost_details': str(run / 'cost-summary.json'),
            'independent_audit': str(run / 'audit-curve.json')}
