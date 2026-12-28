"""Observed contexts and delayed formal returns, with explicit source lineage."""
from common import digest, file_sha256, is_validation_group, read_jsonl


def runtime_context(state, training_summary, pool_path, history, iteration):
    """Only pre-dispatch improve observations and current-run accepted history.

Generations count accepted updates in this run, not the model's lifetime.
Missing measurements remain missing. Asset hashes are identity, never numbers
fed into regression.
"""
    samples = read_jsonl(pool_path) if pool_path else []
    groups = {(s['task']['domain'], s['split_group']) for s in samples}
    results = [r for r in training_summary.get('results', [])
               if type(r.get('resolved')) is bool and not r.get('error')]
    return {
        'student_success_rate': sum(r['resolved'] for r in results) / len(results) if results else None,
        'control_success_rate': None,
        'data_train_groups': sum(not is_validation_group(g) for _, g in groups),
        'data_validation_groups': sum(is_validation_group(g) for _, g in groups),
        'data_domain_count': len({d for d, _ in groups}),
        'data_failure_type_count': len({f for s in samples for f in s.get('failure_labels', [])}),
        'model_generation': sum(r.get('accepted') is True and r.get('operator') in ('model', 'data') for r in history),
        'harness_generation': sum(r.get('accepted') is True and r.get('operator') == 'harness' for r in history),
        'data_version': state.get('data_version'),
        'outer_iteration': iteration,
        'attempt_index': 0,
        'student_attempts': 0, 'teacher_attempts': 0, 'temporary_harness_attempts': 0,
        'previous_local_gain': None, 'previous_control_regression_rate': None,
        'previous_training_healthy': None, 'remaining_budget_fraction': None,
        'domain': 'mixed',
    }


def outer_context(state, diagnosis, qualification, history, learning_context=None):
    from controller.state_assets import fingerprint
    return {
        'schema_version': 1,
        'statistical_use': 'learning_context_only_for_v2; identity_fields_audit_only',
        'learning_context': learning_context,
        'formal_state_sha256': digest(state),
        'formal_assets_sha256': digest(fingerprint(state)),
        'student_model': state.get('model'),
        'harness_version': state.get('harness'),
        'accepted_data_path': state.get('data_path'),
        'failure_counts': dict(diagnosis.get('counts') or {}),
        'working_pool_qualification': dict(qualification),
        'previous_attempts': [
            {'iteration': item.get('iteration'), 'operator': item.get('operator'),
             'accepted': item.get('accepted'), 'reason': item.get('reason')}
            for item in history
        ],
        'excluded_evidence': ['audit', 'meta_eval', 'sealed_test'],
    }


def formal_measurement(record, contextual=False):
    """Preserve measured (including rejected) gain separately from acceptance.

No candidate means no measured performance difference. A no-op formal commit
has zero applied change, which must not be misreported as a measured zero gain.
"""
    gate = record.get('gate')
    measured = isinstance(gate, dict) and gate.get('delta') is not None
    accepted = record.get('accepted')
    return {
        'schema_version': 1,
        'evidence_scope': 'adaptive_selection_not_final_test',
        'iteration': record['iteration'],
        'operator': record['operator'],
        'input_state_sha256': record.get('input_state_sha256'),
        'result_state_sha256': digest(record['state']) if 'state' in record else None,
        'candidate_evaluated': measured,
        'formal_accepted': accepted,
        'measured_candidate_gain': gate['delta'] if measured else None,
        'applied_system_gain': (gate['delta'] if accepted else 0.0) if measured else None,
        'no_formal_state_change': accepted is False,
        'acceptance_rule': gate.get('acceptance_rule') if gate else None,
        'paired_gate': gate,
        'baseline_metrics': record.get('gate_baseline_metrics'),
        'candidate_metrics': record.get('candidate_selection_metrics'),
        'confirmation': record.get('gate_confirmation'),
        'termination_reason': record.get('reason'),
        'nested_stop_reason': (record.get('nested') or {}).get('stop_reason'),
        'posterior_update': ('one_outer_acceptance_label_and_one_formal_gain_likelihood'
                             if contextual else 'one_outer_acceptance_label_only'),
        'gain_used_for_selection': contextual,
        'reward_target': 'realized_formal_gain' if contextual else None,
        **({'candidate_batch': record['candidate_batch']} if record.get('candidate_batch') else {}),
    }


def record_formal_measurements(config, output, record, *, learn_outer=True, learn_inner=True):
    from controller import decision_router
    from controller.belief_events import outer_success
    if not decision_router.tree_enabled(config) or outer_success(record) is None:
        return
    contextual = decision_router.contextual_enabled(config)
    payload = formal_measurement(record, contextual=contextual)
    if decision_router.inner_reward_settings(config) is not None:
        selected_author = (((record.get('nested') or {}).get('selected_info') or {})
                           .get('bayes_decision'))
        payload['inner_credit'] = {
            'selected_candidate_decision_id': (selected_author.get('decision_id')
                if record['operator'] in ('harness', 'model') and selected_author else None),
            'data_joint_credit_sha256': digest(record['data_joint_credit'])
                if record.get('data_joint_credit') else None,
        }
        if record.get('candidate_batch'):
            payload['inner_credit']['batch_id'] = record['candidate_batch']['batch_id']
    decision_router.record_measurement(config, output, record['bayes_decision'],
                                       'formal', payload)
    realized = None
    if contextual:
        realized = _realized_gain(record)
        if decision_router.inner_reward_settings(config) is not None and record['accepted'] and realized <= 0:
            raise ValueError('Fixed-3 accepted selection requires positive measured formal gain')
        if learn_outer:
            decision_router.record_reward(config, output, record['bayes_decision'],
                'outer-terminal', realized, evidence={
                    'formal_measurement': payload,
                    'semantics': 'accepted_measured_gain_else_zero_adopted_change',
                })
    if not learn_inner:
        return
    # Only the actual selected H/M author is associated with the formal result.
    # Unselected local candidates and individual Data sources receive no made-up
    # formal outcome. This association never changes their local Beta label.
    selected = ((record.get('nested') or {}).get('selected_info') or {})
    author = selected.get('bayes_decision')
    if record.get('candidate_batch') and record['operator'] in ('harness', 'model'):
        _record_candidate_batch(config, output, record, payload)
    elif record['operator'] in ('harness', 'model') and author is not None:
        decision_router.record_measurement(config, output, author, 'formal', {
            **payload,
            'outer_decision_id': record['bayes_decision']['decision_id'],
            'attribution': 'selected_candidate_association_not_causal_credit',
            'posterior_update': ('formal_bonus_updated_local_outcome_unchanged'
                if decision_router.inner_reward_settings(config) is not None
                else 'none_local_outcome_unchanged'),
        })
        if contextual:
            decision_router.record_reward(config, output, author, 'candidate-terminal', realized,
                evidence={'outer_decision_id': record['bayes_decision']['decision_id'],
                          'formal_accepted': record['accepted'],
                          'measured_candidate_gain': payload['measured_candidate_gain'],
                          'semantics': 'selected_candidate_realized_adopted_gain'})
    credit = record.get('data_joint_credit')
    if contextual and credit and credit.get('components'):
        components = []
        db = decision_router.store(config, output)
        for component in credit['components']:
            if component.get('decision_id'):
                saved = db.decision(component['decision_id'])
                if saved is None:
                    raise ValueError('Data credit names a missing source decision')
                components.append({'decision': saved['decision'], 'weight': component['weight']})
            else:
                components.append({'kind': 'background_pool',
                    'background_kind': component.get('background_kind', 'unattributed_assistance'),
                    'background_context': component.get('background_context',
                        record.get('bayesian_runtime_context', {})),
                    'weight': component['weight']})
        if any('decision' in item for item in components):
            decision_router.record_joint_reward(config, output, components,
                'data-pool:' + record['bayes_decision']['decision_id'], realized,
                evidence={'outer_decision_id': record['bayes_decision']['decision_id'],
                          'provenance': credit, 'formal_accepted': record['accepted'],
                          'attribution': 'joint_additive_prediction_not_individual_causal_effect'})


def _record_candidate_batch(config, output, record, outer_payload):
    """One formal outcome per author; unchosen gains remain measurements."""
    from controller import decision_router
    from controller.operator_session import record_terminal_zero
    from types import SimpleNamespace
    batch = record['candidate_batch']
    measurements = batch['candidates']
    winner = batch['winner_id']
    committed = [m for m in measurements if m['committed']]
    if ((len(committed) != int(winner is not None)) or
            bool(winner) != record['accepted'] or
            (committed and (committed[0]['candidate_id'] != winner or
             digest(committed[0]['candidate_state']) != digest(record['state']) or
             committed[0]['gate_passed'] is not True))):
        raise ValueError('Candidate batch does not match the single committed state')
    db = decision_router.store(config, output)
    measured_decisions = set()
    trials = (record.get('nested') or {}).get('trials', [])
    trial_by_decision = {(t.get('info', {}).get('bayes_decision') or {}).get('decision_id'): t
                         for t in trials if t.get('info', {}).get('bayes_decision')}
    for measurement in measurements:
        did = measurement.get('proposal_decision_id')
        if not did:
            raise ValueError('A measured batch candidate lacks its proposal decision')
        if did in measured_decisions:
            raise ValueError('One author decision cannot own multiple candidate measurements')
        measured_decisions.add(did)
        trial = trial_by_decision.get(did)
        saved = db.decision(did)
        if (saved is None or trial is None or trial.get('local', {}).get('local_pass') is not True
                or digest(trial.get('candidate')) != digest(measurement['candidate_state'])):
            raise ValueError('Formal candidate is not its verified local proposal')
        author = saved['decision']
        adopted = measurement['candidate_id'] == winner
        gain = float(measurement['measured_gain'])
        payload = {**outer_payload, 'candidate_batch': None,
            'batch_id': batch['batch_id'], 'batch_candidate_id': measurement['candidate_id'],
            'outer_decision_id': record['bayes_decision']['decision_id'],
            'candidate_state_sha256': digest(measurement['candidate_state']),
            'candidate_evaluated': True, 'formal_accepted': adopted,
            'gate_passed': measurement['gate_passed'], 'committed': adopted,
            'measured_candidate_gain': gain, 'applied_system_gain': gain if adopted else 0.0,
            'no_formal_state_change': not adopted, 'paired_gate': measurement['gate'],
            'baseline_metrics': measurement['baseline_metrics'],
            'candidate_metrics': measurement['candidate_metrics'],
            'confirmation': measurement['confirmation'],
            'attribution': ('selected_candidate_association_not_causal_credit' if adopted
                            else 'evaluated_candidate_not_committed')}
        decision_router.record_measurement(config, output, author, 'formal', payload)
        decision_router.record_reward(config, output, author, 'candidate-terminal',
            gain if adopted else 0.0, evidence={
                'outer_decision_id': record['bayes_decision']['decision_id'],
                'formal_accepted': adopted, 'batch_id': batch['batch_id'],
                'batch_candidate_id': measurement['candidate_id'],
                'measured_candidate_gain': gain,
                'semantics': 'candidate_realized_adopted_gain_else_zero'})
    for did, trial in trial_by_decision.items():
        if did not in measured_decisions and trial.get('complete') is True and trial.get('local', {}).get('local_pass') is True:
            record_terminal_zero(config, SimpleNamespace(run_root=output),
                trial['info']['bayes_decision'], trial['index'], 'not_promoted_to_selection')


def _realized_gain(record):
    import math
    if record['accepted'] is not True:
        return 0.0
    value = (record.get('gate') or {}).get('delta')
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError('Accepted contextual reward requires a measured finite gate delta')
    if not -1 <= value <= 1:
        raise ValueError('Formal success-rate gain must be in [-1, 1]')
    return float(value)


def data_training_credit(pool_path, preparation, training_info, training_result_path):
    """Join sealed source lineage to actual training draws, never pool size alone."""
    from learning.source_provenance import joint_training_provenance
    from infra import InspectionRequired
    descriptor = preparation.get('source_provenance')
    if not descriptor:
        raise InspectionRequired('Contextual Data training is missing source provenance')
    if file_sha256(descriptor['path']) != descriptor['sha256']:
        raise InspectionRequired('Data provenance changed before formal evaluation')
    if file_sha256(training_result_path) != training_info.get('training_result_sha256'):
        raise InspectionRequired('Data training result differs from verified trainer summary')
    return joint_training_provenance(pool_path, descriptor['path'], training_result_path)
