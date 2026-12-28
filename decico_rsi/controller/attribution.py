"""Attribution ledger for the two-axis machinery (MetaRSI-v1 vertical + meta).

The base loop already writes history.json / harness_attempts / recipe_history
and per-operator summaries. This module adds the two things those lack for the
rule-revision axes:

  * a per-iteration "generated-not-selected" breakdown — the proposals the
    operators produced that the loop discarded BEFORE a gate (harness proposals
    rejected inside the operator, synthetic tasks the trusted validation
    rejected, model recipes that were deterministic fallbacks) — because
    redirecting this waste is exactly what the vertical reviser should see;
  * a per-term summary the meta scheduler reads when it revises phi.

It is pure aggregation over dicts the loop already produces; it does not
touch the protected evidence chain.
"""
from common import write_json


def generated_not_selected(operator, info, model_summary, data_summary, *, proposal_rejected=False):
    """Count the proposals that reached the operator but were discarded before
    a gate. Returns a dict; missing sources default to 0."""
    counts = {'harness_proposals_rejected': 0, 'synth_tasks_rejected': 0,
              'model_deterministic_fallback': 0}
    if operator == 'harness' and isinstance(info, dict):
        derivation = info.get('derivation') or {}
        if derivation.get('source', '').startswith('deterministic'):
            counts['harness_proposals_rejected'] += 1
    if operator == 'harness' and proposal_rejected:
        counts['harness_proposals_rejected'] = max(1, counts['harness_proposals_rejected'])
    if operator == 'data' and isinstance(data_summary, dict):
        receipts = data_summary.get('preparation_receipts')
        if receipts is not None:
            counts['synth_tasks_rejected'] = receipts['synth_tasks_rejected']
            counts['harness_proposals_rejected'] = receipts['harness_proposals_rejected']
            counts['synthesis_attempts_failed'] = receipts['synthesis_attempts_failed']
        else:
            validation = data_summary.get('validation') or {}
            counts['synth_tasks_rejected'] += validation.get(
                'rejected_total', len(validation.get('rejected') or []))
    if operator in ('model', 'data') and isinstance(model_summary, dict):
        derivation = model_summary.get('derivation') or {}
        if derivation.get('source') == 'deterministic_fallback':
            counts['model_deterministic_fallback'] += 1
    return counts


def outcome_summary(history):
    """Use committed final verdicts; raw/mean scores do not imply acceptance."""
    return {
        'attempts': len(history),
        'accepted': sum(bool(h.get('accepted')) for h in history),
        'final_gate_rejections': sum(bool(h.get('gate')) and not h.get('accepted', False) for h in history),
        'invalid_candidates': sum(h.get('reason') == 'invalid_candidate' for h in history),
        'final_net_gains': [h['gate'].get('net_gains') for h in history if h.get('gate')],
        'interpretation': ('Only accepted and final gate are task acceptance evidence. '
                           'gate_raw, repeat means, training health and data readiness are not final gains. '
                           'Zero attempts means untested, not performing well.'),
    }


def operator_view(target, history, harness_attempts, data_summaries,
                   model_derivations, diagnosis):
    """The vertical reviser's feedback for one operator: its recent
    invocations (what it proposed + the verdict) and where it wasted work.

    history entries carry 'operator', 'gate' (including data-trained models), 'cost_units',
    'generated_not_selected'. We surface the target's slice only, with enough
    detail for a controlled edit and no task ids / answers (the leak guards
    on the policy prompt also apply to this payload).
    """
    invocations = [h for h in history if h.get('operator') == target][-12:]
    waste = {
        'harness_proposals_rejected': sum(
            (h.get('generated_not_selected') or {}).get('harness_proposals_rejected', 0)
            for h in invocations),
        'synth_tasks_rejected': sum(
            (h.get('generated_not_selected') or {}).get('synth_tasks_rejected', 0)
            for h in invocations),
        'model_deterministic_fallback': sum(
            (h.get('generated_not_selected') or {}).get('model_deterministic_fallback', 0)
            for h in invocations),
    }
    if target == 'harness':
        attempts = []
        for a in harness_attempts[-24:]:
            attempts.append({
                'iteration': a.get('iteration'), 'suboperator': a.get('suboperator'),
                'evidence_refs': a.get('evidence_refs'),
                'verdict': a.get('verdict')})
        return {'invocations': invocations, 'outcomes': outcome_summary(invocations), 'waste': waste,
                'attempt_ledger': attempts,
                'diagnosis_counts': (diagnosis or {}).get('counts')}
    if target == 'data':
        return {'invocations': invocations, 'outcomes': outcome_summary(invocations), 'waste': waste,
                'synthesis_validations': data_summaries[-6:],
                'diagnosis_counts': (diagnosis or {}).get('counts')}
    if target == 'model':
        return {'invocations': invocations, 'outcomes': outcome_summary(invocations), 'waste': waste,
                'recipe_derivations': model_derivations[-12:],
                'diagnosis_counts': (diagnosis or {}).get('counts')}
    return {'invocations': invocations, 'outcomes': outcome_summary(invocations), 'waste': waste}


def term_gain(history_slice):
    """Mean adopted, confirmed selection gain; unadopted candidates score zero.

    Data now trains and gates a model, so it uses the same metric. Verified
    pool growth remains diagnostic evidence, not a claimed performance gain.
    """
    total = 0.0
    n = 0
    for h in history_slice:
        gain = 0.0
        gate = h.get('gate')
        if gate and 'paired_one_sided_p' in gate:
            gain = gate.get('delta', 0.0) if h.get('accepted') else 0.0
        total += gain
        if h.get('operator') in ('model', 'harness', 'data'):
            n += 1
    return total / n if n else 0.0


def term_summary(term_index, iters, history_slice, policy_version,
                 total_cost, output_dir=None):
    summary = {
        'term': term_index,
        'iterations': list(iters),
        'operators': {h.get('operator'): 0 for h in history_slice},
        'outcomes_by_operator': {op: outcome_summary([h for h in history_slice if h.get('operator') == op])
                                 for op in ('data', 'model', 'harness')},
        'accepted_iterations': sum(1 for h in history_slice if h.get('accepted')),
        'mean_term_gain': term_gain(history_slice),
        'policy_version': policy_version,
        'total_cost_units': total_cost,
        'generated_not_selected': {
            'harness_proposals_rejected': sum(
                (h.get('generated_not_selected') or {}).get('harness_proposals_rejected', 0)
                for h in history_slice),
            'synth_tasks_rejected': sum(
                (h.get('generated_not_selected') or {}).get('synth_tasks_rejected', 0)
                for h in history_slice),
            'model_deterministic_fallback': sum(
                (h.get('generated_not_selected') or {}).get('model_deterministic_fallback', 0)
                for h in history_slice),
        },
    }
    for h in history_slice:
        op = h.get('operator')
        if op:
            summary['operators'][op] = summary['operators'].get(op, 0) + 1
    if output_dir is not None:
        write_json(output_dir, summary)
    return summary
