"""Real adapters for nested candidate construction; outer gate stays in rsi_loop."""
import copy
from pathlib import Path

from common import digest, file_sha256, read_json, read_jsonl, write_json
from controller import nested_search
from controller.state_assets import fingerprint


def enabled(config):
    return config.get('nested_rsi', {}).get('enabled', False)


def _history(local_trials, previous, operator):
    """Expose local feedback using a separate scope, never invent outer acceptance."""
    result = copy.deepcopy(previous)
    for trial in local_trials:
        info = trial.get('info', {})
        if operator == 'model':
            result.append(dict(recipe=info.get('recipe'), pool_sha256=info.get('pool_sha256'),
                               health=info.get('health'), local=trial.get('local'),
                               invalid=trial.get('reason'), evidence_scope='inner_improve'))
        else:
            from harness import attempts
            effect = dict(trial.get('local') or {})
            effect.update(evidence_scope='inner_improve', production_accepted=False)
            if trial.get('rejected'):
                effect.update(invalid=trial['reason'], rejection_feedback=info.get('feedback'))
            else:
                # Legacy ledger expects accepted; its scope is explicitly local here.
                effect['accepted'] = effect.get('local_pass', False)
            attempts.record(result, trial['index'], info.get('suboperator') or
                            (info.get('proposal') or {}).get('suboperator'),
                            info.get('proposal'), (info.get('derivation') or {}).get('evidence_refs'), effect)
    return result


def search(operator, state, diagnosis, improve, config, output, iteration,
           attempts, recipe_history, harness_policy, model_policy, qualification,
           run_root=None, advice_request=None, failure_priorities=None):
    from operators import harness_rsi, model_rsi, teacher_advisor
    from controller import failure_analyzer, assistance_protocol as assistance
    from controller.advice_evidence import diagnosis_view
    from learning.learning_feedback import learning_view
    from modeling import client
    from evaluation import runner

    assisted = assistance.enabled(config, operator)
    if assisted and run_root is None:
        raise ValueError('Assistance requires a durable run root')

    session_engine = assisted and assistance.use_session_engine(config)

    def propose(parent, local_diagnosis, trials, index, directory):
        source = ('teacher_recipe' if advice_request else 'student_initial') if operator == 'model' else (
            'teacher_direct' if assisted and index == 2 else 'student_initial' if index == 0 else 'student_revision')
        audit = {'proposal_source': source}
        try:
            if operator == 'harness':
                precomputed = None
                if source == 'teacher_direct':
                    contexts = harness_rsi.observed_domain_contexts(local_diagnosis)
                    refs = {'diagnosis': diagnosis_view(local_diagnosis)}
                    for t in trials:
                        refs['attempt_' + str(t['index'])] = {
                            'proposal': t.get('info', {}).get('proposal'), 'local': t.get('local'),
                            'reason': t.get('reason'), 'feedback': t.get('info', {}).get('feedback')}
                    evidence = {'references': refs, 'current_artifact': read_json(Path(state['harness'])/'artifact.json'),
                        'immutable_domain_contexts': contexts, 'allowed_surfaces': harness_policy['suboperators'],
                        'change_schemas': {k: str(v['change']) for k, v in harness_rsi._CHANGE_SCHEMAS.items()}}
                    result = teacher_advisor.request('harness', evidence, config, run_root,
                        f'harness-{iteration}', lambda value: harness_rsi.validate_proposal_shape(value, contexts, harness_policy))
                    audit['advice'] = result
                    if not result['valid']:
                        raise nested_search.CandidateRejected('invalid_advice', audit)
                    precomputed = {'proposal': result['proposal'], 'records': result['records'],
                        'derivation': {'source': source, 'suboperator': result['proposal']['suboperator'],
                                       'evidence_refs': result['proposal']['evidence_refs'],
                                       'rationale': result['proposal']['diagnosis']}}
                kwargs = {'precomputed': precomputed} if precomputed is not None else {}
                candidate, info = harness_rsi.propose(parent, local_diagnosis, directory / 'versions',
                    directory / 'proposal.json', _history(trials, attempts, operator), harness_policy, **kwargs)
            else:
                pool_sha = file_sha256(state['data_path'])
                audit['pool_sha256'] = pool_sha
                recipe_proposal = None
                if advice_request:
                    matching = [h for h in recipe_history if h.get('pool_sha256') == pool_sha]
                    reference = {k: (state.get('recipe') or config['training']).get(k, 'uniform')
                                 for k in config['recipe_space']}
                    evidence = {**advice_request['evidence'], 'reference_recipe': reference,
                        'recipe_space': model_policy['recipe_space'],
                        'tried_recipes': [h.get('recipe') for h in matching if h.get('recipe')]}
                    def validate(value):
                        action = value.get('action')
                        if action in ('needs_data', 'no_supported_recipe'):
                            return
                        if action != 'propose_recipe':
                            raise ValueError('Unknown advice action')
                        recipe = model_rsi.validate_recipe(value.get('proposed_recipe'), reference,
                                                          model_policy['recipe_space'], matching)
                        changed = [k for k in reference if recipe[k] != reference[k]]
                        if value.get('changed_dimension') != changed[0]:
                            raise ValueError('changed_dimension disagrees with recipe')
                    result = teacher_advisor.request('model', evidence, config, run_root,
                                                     advice_request['request_id'], validate)
                    audit.update(advice=result, advice_request_id=advice_request['request_id'])
                    if not result['valid']:
                        raise nested_search.CandidateRejected('invalid_advice', audit)
                    value = result['proposal']
                    if value['action'] != 'propose_recipe':
                        raise nested_search.CandidateRejected(value['action'], audit)
                    recipe_proposal = {'recipe': value['proposed_recipe'],
                        'derivation': {'source': source, 'advice_request_id': advice_request['request_id'],
                                       'advice_sha256': digest(result), 'rationale': value['diagnosis'],
                                       'evidence_refs': value['evidence_refs']}}
                kwargs = ({'recipe_proposal': recipe_proposal, 'strict': True,
                           'failure_priorities': failure_priorities} if assisted else {})
                candidate, info = model_rsi.run(parent, state['data_path'], config, directory / 'training',
                    iteration, _history(trials, recipe_history, operator), diagnosis=local_diagnosis,
                    model_policy=model_policy, qualification=qualification, **kwargs)
            return candidate, {**info, **audit}
        except assistance.AssistanceUnavailable as exc:
            raise nested_search.CandidateRejected('assistance_budget_exhausted', {**audit, 'error': str(exc)}) from exc
        except harness_rsi.ProposalRejected as exc:
            raise nested_search.CandidateRejected(str(exc), {**audit,
                'suboperator': (exc.derivation or {}).get('suboperator'),
                'proposal': exc.proposal, 'derivation': exc.derivation, 'feedback': exc.feedback}) from exc
        except RuntimeError as exc:
            if not hasattr(exc, 'recipe'):
                raise
            info = {**audit, 'recipe': exc.recipe, 'pool_sha256': file_sha256(state['data_path'])}
            if isinstance(exc, assistance.TrainingHealthRejected):
                info.update(failure_kind='training_health_rejected', health=exc.health)
            raise nested_search.CandidateRejected(str(exc), info) from exc
        except ValueError as exc:
            if operator != 'model' or (str(exc) != 'recipe space exhausted' and
                                      not str(exc).startswith('Invalid Student recipe')):
                raise
            raise nested_search.CandidateRejected(str(exc), {**audit, 'failure_kind': 'proposal_invalid'}) from exc

    def evaluate(rows, current, cfg, directory):
        result = runner.evaluate(rows, current, cfg, directory)
        return {**result, 'results': [learning_view(r) for r in result['results']]}

    def feedback(results, previous, directory):
        directory.mkdir(parents=True, exist_ok=True)
        report = failure_analyzer.analyze(results, directory / 'diagnosis.json', client_model=state['model'])
        report['output_tokens'] = sum(r.get('usage', {}).get('completion_tokens', 0)
                                      for r in report.get('llm_records', []))
        return report

    def ensure(current):
        if current.get('adapter_path'):
            client.ensure_served(client.BASE_MODEL_NAME)
            client.hot_load_lora(current['model'], current['adapter_path'])

    def release(current):
        if operator == 'model' and current['model'] != state['model']:
            model_rsi.unload_adapter(current['model'])

    if session_engine:
        from controller import operator_session
        from operators.harness_v2 import HarnessSessionStrategy
        from operators.model_v2 import ModelSessionStrategy
        # Panel selection sees the initial diagnosis; proposal constructors see
        # only development evidence, never this session's reserved task outcomes.
        try:
            target, control, _, _ = operator_session.freeze_panels(
                improve, diagnosis, nested_search.settings(config, operator),
                assistance.settings(config)[operator], allow_partial_targets=True,
                role_registry=run_root if assistance.is_v4(config) else None, session_id=str(Path(output).resolve()))
            scoped = operator_session.proposal_diagnosis(diagnosis, target + control)
        except operator_session.SessionStopped:
            scoped = {'counts': {}, 'evidence': []}  # engine records insufficient_evidence
        if operator == 'harness':
            strategy = HarnessSessionStrategy(state, scoped, config, iteration,
                                               attempts, harness_policy, run_root)
        else:
            strategy = ModelSessionStrategy(state, scoped, config, output, iteration,
                recipe_history, model_policy, qualification, run_root, failure_priorities)
        candidate, info = operator_session.run(
            operator, state, diagnosis, improve, config, output, strategy, evaluate, feedback,
            ensure=ensure, release=release,
            context=dict(iteration=iteration, attempts=attempts, recipe_history=recipe_history,
                         panel_role_root=str(run_root) if assistance.is_v4(config) else None,
                         harness_policy=harness_policy, model_policy=model_policy,
                         qualification=qualification))
        ensure(candidate)
        return candidate, info

    candidate, info = nested_search.run(
        operator, state, diagnosis, improve, config, output, propose, evaluate, feedback,
        ensure=ensure, release=release, first_local_pass=assisted,
        context=dict(iteration=iteration, attempts=attempts, recipe_history=recipe_history,
                     harness_policy=harness_policy, model_policy=model_policy, qualification=qualification,
                     advice_request=advice_request, failure_priorities=failure_priorities))
    ensure(candidate)
    return candidate, info


def prepare_data(state, diagnosis, improve, pool_path, config, output, task_failures, **kwargs):
    """Instrument the existing adaptive Data loop; do not substitute a mock generator."""
    from operators import data_rsi
    initial = copy.deepcopy(state)
    assets = fingerprint(state)
    root = Path(output)
    contract = dict(operator='data', input_state_sha256=digest(state), input_assets=assets,
                    local_objective='verified learning experience and coverage',
                    outer_objective='student task performance after fixed-recipe training',
                    production_accepted=False, auxiliary_harness_is_production=False)
    if (root / 'nested-contract.json').exists():
        if read_json(root / 'nested-contract.json') != contract:
            raise nested_search.NestedIntegrityError('Data nested contract changed')
    from learning.ordered_pool import recover_preparation
    recovered = recover_preparation(root, contract, state, diagnosis, improve, pool_path, config, kwargs.get('harness_policy'))
    if recovered is not None:
        return recovered
    write_json(root / 'nested-contract.json', contract)
    try:
        candidate, info = data_rsi.run(state, diagnosis, improve, pool_path, config, output,
                                       task_failures, **kwargs)
    except data_rsi.DataPreparationDeferred as exc:
        write_json(root / 'nested-summary.json', {**contract, 'status': 'no_candidate',
                                                  'stop_reason': str(exc), 'outer_verdict': 'not_run'})
        raise
    if state != initial or fingerprint(state) != assets:
        raise nested_search.NestedIntegrityError('Data preparation mutated formal state')
    changed = {k for k in set(candidate) | set(initial) if candidate.get(k) != initial.get(k)}
    if not changed <= {'data_path', 'data_version'}:
        raise nested_search.NestedIntegrityError('Data preparation changed non-data surfaces')
    samples = read_jsonl(candidate['data_path'])
    origins, assistance = {}, {}
    for sample in samples:
        origin = sample.get('origin', 'organic')
        origins[origin] = origins.get(origin, 0) + 1
        arm = sample.get('assistance', {}).get('arm')
        if arm:
            assistance[arm] = assistance.get(arm, 0) + 1
    nested = {**contract, 'status': 'candidate_ready', 'outer_verdict': 'pending',
              'pool_sha256': file_sha256(candidate['data_path']),
              'pool_size': len(samples), 'new_samples': info['new_samples'],
              'cycles': info.get('cycles'), 'readiness': info.get('readiness'),
              'pool_origins': origins, 'pool_assistance_arms': assistance,
              'output_tokens': info.get('output_tokens', 0),
              'cost_scope': 'inherited Data completion-token ledger; excludes some proposal calls',
              'note': 'Counts describe the entire candidate pool, not only newly generated samples.'}
    write_json(root / 'nested-summary.json', nested)
    return candidate, {**info, 'nested': nested}


def outer_receipt(step, operator, local, candidate, gate):
    """Link local evidence to the one outer decision without rewriting local receipts."""
    receipt = dict(operator=operator, local_status=local.get('status'),
                   candidate_state_sha256=digest(candidate), candidate_assets=fingerprint(candidate),
                   outer_accepted=gate['accepted'], outer_delta=gate['delta'],
                   local_does_not_imply_outer_success=True)
    write_json(Path(step) / 'nested-outer-link.json', receipt)
    return receipt


def inherit_local_experience(operator, local, attempts, recipes):
    """Persist local evidence separately from the outer verdict across iterations."""
    trials = local.get('trials', [])
    if operator == 'harness':
        attempts.extend(_history(trials, [], 'harness'))
    elif operator == 'model':
        recipes.extend(_history(trials, [], 'model'))
