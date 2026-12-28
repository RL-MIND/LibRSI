"""Rebuildable improvement experience; committed history is the authority.

This is an experiment ledger, not an automatically approved SFT dataset.
Selection acceptance is explicitly not a causal or generalization label.
"""
from common import digest, write_json


def build(history):
    records = []
    if [row.get('iteration') for row in history] != list(range(len(history))):
        raise ValueError('Experience requires contiguous committed history')
    for row in history:
        gate = row.get('gate') or {}
        if gate and bool(gate.get('accepted')) != bool(row.get('accepted')):
            raise ValueError('Experience verdict contradicts gate')
        item = {
            'iteration': row['iteration'], 'operator': row['operator'],
            'suboperator': row.get('suboperator'),
            'policy_version': row.get('policy_version'),
            'input_state_sha256': row.get('input_state_sha256'),
            'output_state_sha256': digest(row['state']),
            'diagnosis_sha256': row.get('diagnosis_sha256'),
            'hypothesis_ids': row.get('hypothesis_ids', []),
            'accepted': bool(row.get('accepted')),
            'outcome': ('selection_accepted' if row.get('accepted') else
                        row.get('reason', 'selection_rejected')),
            'selection_evidence': {k: gate[k] for k in (
                'delta', 'gains', 'regressions', 'net_gains', 'total',
                'acceptance_rule', 'paired_one_sided_p') if k in gate},
            'cost': {'proxy_units': row.get('cost_units'),
                     'elapsed_seconds': row.get('seconds'),
                     'scope': 'legacy proxy; not complete token or GPU accounting'},
            'derivation': row.get('derivation'),
            'error': row.get('error'),
            'label_scope': 'adaptive_selection_only; mechanism_unverified',
        }
        item['experience_id'] = digest(item)
        records.append(item)
    return {'schema_version': 1, 'history_sha256': digest(history),
            'records': records, 'automatic_training_admission': False}


def sync(output, history):
    """Atomic derived view; safe to rebuild after a crash, with no duplicates."""
    result = build(history)
    write_json(output, result)
    return result


def prompt_view(history, limit=12):
    """Only compact past outcomes, no transcripts or holdout task identifiers."""
    if type(limit) is not int or limit < 1:
        raise ValueError('Experience limit must be positive')
    view = build(history)
    return [{'operator': r['operator'], 'suboperator': r['suboperator'],
             'outcome': r['outcome'],
             'net_gain': r['selection_evidence'].get('delta'),
             'proxy_cost': r['cost']['proxy_units']}
            for r in view['records'][-limit:]]
