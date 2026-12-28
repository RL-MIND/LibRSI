"""Original DeciCo candidate construction, extracted from the controller loop."""
from librsi.api import Operator, Availability, OperatorResult


class DeciCoData(Operator):
    kind = 'data'

    def improve(self, c, services):
        from operators import nested_rsi, data_rsi, model_rsi
        from controller import decision_router
        x = c._legacy
        if 'data_candidate' not in x['cache']:
            prepare = nested_rsi.prepare_data if nested_rsi.enabled(c.config) else data_rsi.run
            candidate, data_info = prepare(c.state, c.diagnosis, c.improve_rows,
                c.working_pool, c.config, x['run_root'] / 'data-preparation' / f'{c.iteration:03d}',
                x['task_failures'], run_root=x['run_root'], data_policy=x['data_policy'],
                qualification=x['q'], on_progress=x['save_data_progress'],
                harness_policy=x['harness_policy'])
            x['cache'].update(data_candidate=candidate, data_info=data_info)
        candidate, data_info = x['cache']['data_candidate'], x['cache']['data_info']
        record = x['record']
        record.update(validation=data_info.get('validation'), data_summary=data_info,
                      pool_size_after=data_info['pool_size'], data_pool_added=data_info['new_samples'])
        x['save_data_progress'](data_info.get('working_pool', candidate['data_path']))
        trained, info = model_rsi.run(candidate, candidate['data_path'], c.config,
            c.workdir / 'model', c.iteration, x['recipe_history'], diagnosis=c.diagnosis,
            model_policy=x['model_policy'], qualification=x['q'], training_role='data')
        record['derivation'] = info.get('derivation')
        if decision_router.contextual_enabled(c.config):
            from controller.decision_evidence import data_training_credit
            record['data_joint_credit'] = data_training_credit(candidate['data_path'], data_info,
                info, c.workdir / 'model' / 'training' / 'result.json')
        if nested_rsi.enabled(c.config):
            record['nested'] = data_info['nested']
        return OperatorResult(trained, info)


class DeciCoHarness(Operator):
    kind = 'harness'

    def improve(self, c, services):
        return _search(c, self.kind)


class DeciCoModel(Operator):
    kind = 'model'

    def available(self, c):
        if not c.model_qualification.get('qualified'):
            return Availability(False, 'formal_data_unqualified')
        from controller import assistance_protocol
        if assistance_protocol.use_session_engine(c.config):
            from controller.model_session import scheduling_availability
            from common import write_json
            x = c._legacy
            result = scheduling_availability(x['run_root'], c.state, c.config,
                x['model_policy'], x['q'])
            write_json(c.workdir / 'model-availability.json', result)
            return Availability(result['available'], result.get('reason', 'ready'),
                                {k: v for k, v in result.items() if k not in ('available', 'reason')})
        return Availability(True)

    def improve(self, c, services):
        return _search(c, self.kind)


def _search(c, kind):
    from operators import nested_rsi, model_rsi, harness_rsi
    from common import digest
    from controller.stage_journal import run_once
    x = c._legacy
    if nested_rsi.enabled(c.config):
        candidate, info = nested_rsi.search(kind, c.state, c.diagnosis, x['subset'], c.config,
            c.workdir / 'nested', c.iteration, x['harness_attempts'], x['recipe_history'],
            x['harness_policy'], x['model_policy'], x['q'], run_root=x['run_root'],
            advice_request=x.get('advice_request'), failure_priorities=x.get('frozen_priorities'))
        x['record']['nested'] = info['nested']
    elif kind == 'harness':
        candidate, info = run_once(c.workdir / 'stages' / 'harness',
            {'state_digest': digest(c.state), 'diagnosis_digest': digest(c.diagnosis),
             'attempts_digest': digest(x['harness_attempts']), 'policy_version': x['policy_version'],
             'input_state_sha256': digest(c.state), 'diagnosis_sha256': digest(c.diagnosis), 'hypothesis_ids': [p['hypothesis_id']
                 for p in c.diagnosis.get('testable_hypotheses', [])]},
            lambda: harness_rsi.propose(c.state, c.diagnosis, x['run_root'] / 'harness' / 'versions',
                c.workdir / 'proposal.json', x['harness_attempts'], harness_policy=x['harness_policy']))
    else:
        candidate, info = model_rsi.run(c.state, c.state['data_path'], c.config,
            c.workdir / 'model', c.iteration, x['recipe_history'], diagnosis=c.diagnosis,
            model_policy=x['model_policy'], qualification=x['q'])
    x['record']['derivation'] = info.get('derivation')
    if kind == 'harness':
        x['record']['suboperator'] = info.get('suboperator')
    return OperatorResult(candidate, info)

