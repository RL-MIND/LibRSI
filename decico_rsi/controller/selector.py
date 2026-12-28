"""Select legal operators after count, coverage and concentration constraints.

Protocol 3 uses persisted Beta-Bernoulli Thompson sampling with no LLM vote.
The older LLM/bandit mixture remains available only for legacy protocols.
"""
import random

from common import write_json
from modeling import client as model_client

SYSTEM = ('You are the operator scheduler of an RSI loop. Given the failure '
          'diagnosis, bandit state and eligible operators, choose ONE operator '
          'for this iteration. Reply with ONLY a JSON object: '
          '{"operator": "model|harness|data", "reason": str}. '
          'Rules: data expands verified trajectories then immediately trains and gates a model; harness edits the '
          'agent guidance layer (prompt/workflow/tool notes/context/memory); '
          'model retrains weights (only eligible when the pool qualifies). '
          'Never mention task ids or answers.')


def select(diagnosis, policy, eligible, seed, output, client_model=None,
           scheduler_policy=None, history=None, max_gap=6, balance=None, experience=None,
           config=None, run_root=None, decision_id=None):
    from controller import decision_router
    bayesian = config is not None and decision_router.enabled(config)
    selection_context = {'eligible_before_guards': list(eligible),
                         'attempts': [r.get('operator') for r in (history or [])],
                         'balance': balance, 'max_gap': max_gap}
    if bayesian and (run_root is None or decision_id is None):
        raise ValueError('V3 scheduler requires durable run root and decision identity')

    def bayes_choose(legal, receipt, forced_reason=None):
        decision = decision_router.choose(config, run_root, decision_id=decision_id,
            node='outer.operator', counts=diagnosis.get('counts', {}), legal_actions=legal,
            seed=seed, context=selection_context, forced_reason=forced_reason)
        write_json(output, {**receipt, 'operator': decision['action'],
                            'source': decision['source'], 'bayes_decision': decision})
        return decision['action']
    if not eligible:
        raise ValueError('No eligible operators')
    from controller.assistance_protocol import is_v4
    if config is not None and is_v4(config):
        if decision_router.tree_enabled(config):
            selection_context['observed_context'] = config.get('_bayesian_observed_context')
            selection_context['state_conditioned_posterior'] = decision_router.contextual_enabled(config)
            if decision_router.contextual_enabled(config):
                selection_context['learning_context'] = config.get('_bayesian_runtime_context', {})
        selection_context['feasibility'] = config.get('_operator_feasibility', {})
        selection_context['effective_competition'] = len(eligible) > 1
        return bayes_choose(eligible, {'eligible': list(eligible),
            'feasibility': selection_context['feasibility'],
            'effective_competition': len(eligible) > 1,
            'qualification_policy': 'execution_preconditions_only'})
    if isinstance(max_gap, bool) or not isinstance(max_gap, int) or max_gap < len(eligible):
        raise ValueError('operator_max_gap must be an integer >= eligible operator count')
    if balance:
        limits = [balance.get(k) for k in ('window', 'max_per_window', 'max_consecutive')]
        if any(type(v) is not int or v < 1 for v in limits) or limits[1] > limits[0]:
            raise ValueError('Invalid operator balance limits')
    history = history or []
    # Count attempts, including rejected candidates. Acceptance is never a
    # scheduling quota. Restrict to currently legal operators: an unqualified
    # model operator must not prevent the others from making progress.
    attempt_counts = {op: sum(row.get('operator') == op for row in history)
                      for op in eligible}
    count_balance = {'eligible': list(eligible), 'attempt_counts': attempt_counts}
    count_gap = balance.get('max_count_gap') if balance else None
    if count_gap is not None:
        if type(count_gap) is not int or count_gap < 1:
            raise ValueError('operator balance max_count_gap must be a positive integer')
        minimum = min(attempt_counts.values())
        eligible = [op for op in eligible
                    if attempt_counts[op] < minimum + count_gap]
        count_balance.update({'max_count_gap': count_gap,
                              'permitted': list(eligible),
                              'reason': 'bound cumulative attempt imbalance among eligible operators'})
    last = {op: max((i for i, row in enumerate(history)
                     if row.get('operator') == op), default=-1) for op in eligible}
    unseen = [op for op in eligible if last[op] < 0]
    overdue = [op for op in eligible if len(history) - last[op] >= max_gap]
    forced = unseen or overdue
    if forced:
        chosen = min(forced, key=lambda op: (last[op], eligible.index(op)))
        if bayesian:
            return bayes_choose([chosen], {
                'last_selected': last, 'max_gap': max_gap, 'eligible': list(eligible),
                'count_balance': count_balance, 'coverage_reason': 'unseen' if unseen else 'overdue'},
                forced_reason='coverage_guard')
        write_json(output, {'operator': chosen, 'source': 'coverage_guard',
                            'last_selected': last, 'max_gap': max_gap,
                            'eligible': list(eligible),
                            'count_balance': count_balance,
                            'coverage_reason': 'unseen' if unseen else 'overdue'})
        return chosen
    # Immutable experiment constraints bound concentration; rewards still decide
    # among the remaining choices. Coverage takes precedence over these caps.
    original_eligible = list(eligible)
    balance_record = {'eligible': original_eligible, 'excluded': {}}
    if balance:
        window = balance['window']
        cap = balance['max_per_window']
        consecutive = balance['max_consecutive']
        recent = history[-(window - 1):] if window > 1 else []
        counts = {op: sum(row.get('operator') == op for row in recent)
                  for op in eligible}
        streak = 0
        previous = history[-1].get('operator') if history else None
        for row in reversed(history):
            if row.get('operator') != previous:
                break
            streak += 1
        permitted = []
        for op in eligible:
            reasons = []
            if counts[op] >= cap:
                reasons.append('window_share')
            if op == previous and streak >= consecutive:
                reasons.append('consecutive_limit')
            if reasons:
                balance_record['excluded'][op] = reasons
            else:
                permitted.append(op)
        # Changing eligibility may make all caps infeasible. Do not deadlock:
        # restore the least represented legal choices and explicitly record it.
        if not permitted:
            minimum = min(counts.values())
            permitted = [op for op in eligible if counts[op] == minimum]
            balance_record['relaxation'] = 'no choice satisfies caps; least represented eligible'
        eligible = permitted
        balance_record.update({'counts': counts, 'limits': balance,
                               'permitted': list(eligible)})
    if bayesian:
        return bayes_choose(eligible, {'balance': balance_record, 'count_balance': count_balance})
    probs = policy.probabilities(eligible)
    mix_llm = 0.5
    if scheduler_policy is not None:
        mix_llm = float(scheduler_policy.get('mix_llm', 0.5))
    suggestion = None
    records = []
    try:
        payload = {'diagnosis': {'counts': diagnosis.get('counts'),
                                 'summary': diagnosis.get('summary')},
                   'bandit_probabilities': probs, 'eligible': eligible,
                   'recent_experiments': experience or [],
                   'experience_scope': 'adaptive selection outcomes; not causal proof'}
        import json
        value, records = model_client.structured(
            SYSTEM, json.dumps(payload, ensure_ascii=False), required=['operator', 'reason'],
            model=client_model or model_client.BASE_MODEL_NAME)
        if value.get('operator') in eligible:
            suggestion = value
    except ValueError:
        suggestion = None
    rng = random.Random(seed)
    if suggestion and rng.random() < mix_llm:
        chosen, source = suggestion['operator'], 'llm'
    else:
        chosen, probs = policy.choose(seed, eligible)
        source = 'bandit' if suggestion else 'bandit_fallback_after_invalid_llm'
    write_json(output, {'operator': chosen, 'source': source,
                        'probabilities': probs, 'llm_suggestion': suggestion,
                        'balance': balance_record,
                        'count_balance': count_balance,
                        'llm_records': [{'request_sha256': r['request_sha256']}
                                        for r in records]})
    return chosen


def decision_summary(run_root):
    """Observational telemetry only; never fed back into action selection."""
    from collections import Counter
    from pathlib import Path
    from common import read_json
    receipts=[read_json(p) for p in sorted((Path(run_root)/'bayesian/decisions').glob('*.json'))]
    outer=[r for r in receipts if r['decision']['node']=='outer.operator']
    competitive=sum(len(r['decision']['legal_actions'])>1 for r in outer)
    exclusion=Counter()
    for r in outer:
        for operator, status in (r['request'].get('context') or {}).get('feasibility',{}).items():
            if not status.get('available'):exclusion[operator+':'+status.get('reason','unknown')]+=1
    return {'outer_decisions':len(outer),'competitive_decisions':competitive,
            'effective_competition_rate':competitive/len(outer) if outer else None,
            'chosen_operators':dict(Counter(r['decision']['action'] for r in outer)),
            'exclusion_reasons':dict(exclusion),'used_for_selection':False}
