"""Single-Student method contracts: no auxiliary model identities or weights."""

def enabled(config):
    return config.get('inference_mode') == 'student_only'


def validate(config):
    if not enabled(config):
        return
    from librsi.config import composition
    spec = composition(config)
    if spec['operators']['model']['name'] == 'librsi.operators.dynmeanbo:DynMeanBOModel':
        from librsi.operators.dynmeanbo import assert_student_only
        assert_student_only(config)
        return
    harness = spec['operators']['harness']
    if harness['name'] == 'librsi.operators.reasoningbank:ReasoningBankHarness':
        from librsi.operators.reasoningbank import assert_student_only
        assert_student_only(config)
        if (config.get('operators') != ['harness']
                or config.get('serving_requirements', {}).get('teacher') is not None):
            raise ValueError('ReasoningBank student_only requires Harness-only and no Teacher serving')
        return
    active = config.get('operators')
    valid = False
    if active == ['harness'] and spec['operators']['harness']['name'] == 'ace_harness':
        params = spec['operators']['harness'].get('params', {})
        valid = (params.get('reflector', 'student') == 'student' and
                 params.get('curator', 'student') == 'student' and not params.get('semantic_dedup', False))
    if active == ['model'] and spec['operators']['model']['name'] == 'spin_model':
        valid = True
    if active == ['harness'] and spec['operators']['harness']['name'] in ('gepa_harness', 'metarsi_harness'):
        valid = True
    if active == ['model'] and spec['operators']['model']['name'] == 'llambo_model':
        valid = True
    if active == ['data'] and spec['operators']['data']['name'] in ('rerest_data', 'toolgrad_data'):
        valid = True
    if (not valid or config.get('operator_assistance', {}).get('enabled', False)
            or config.get('teacher') is not None or config.get('data_service') is not None
            or config.get('user_simulator') is not None
            or config.get('serving_requirements', {}).get('teacher') is not None):
        raise ValueError('student_only requires a supported single-operator method and no Teacher/embedding/simulator/assistance')
