"""Opt-in Student-only role bindings for the unchanged DeciCo Data pipeline."""

def enabled(config):
    if 'dynmeanbo_student_data' not in config:return False
    from librsi.operators.dynmeanbo import assert_student_only
    assert_student_only(config)
    return True


def solver_sources(config,defaults):
    return ['student_retry'] if enabled(config) else list(defaults)


def author(state,messages,seed):
    from modeling import client
    from controller.call_meter import phase
    client.ensure_served(state['model'],state.get('adapter_path'))
    with phase('dynmeanbo-data-author'):
        from modeling.reliability_protocol import current as reliability
        options = {'response_format': {'type': 'json_object'}} if reliability() else {}
        try:
            message,usage,sha=client.chat(messages,model=state['model'],seed=seed,temperature=.7,**options)
        except Exception as exc:
            from modeling.generation_failure import terminal
            failure=terminal(exc)
            if failure is None:raise
            return {'response':{'content':None},'generation_failure':failure,'backend':'student',
                'author_contract':'dynmeanbo-current-student-v1','model':state['model'],
                'adapter_path':state.get('adapter_path')}
    if usage.get('finish_reason')!='stop':
        exc=client.StructuredGenerationError('Incomplete Student task author',[message])
        from modeling.generation_failure import terminal
        failure=terminal(exc)
        if failure is None:raise exc
        return {'response':{'content':None},'generation_failure':failure,'backend':'student',
            'author_contract':'dynmeanbo-current-student-v1','model':state['model'],
            'adapter_path':state.get('adapter_path')}
    return {'response':message,'usage':usage,'request_sha256':sha,'backend':'student',
            'author_contract':'dynmeanbo-current-student-v1','model':state['model'],
            'adapter_path':state.get('adapter_path')}


def author_backend(receipt,failed_outcome):
    if receipt.get('backend')=='teacher':return 'teacher'
    if (receipt.get('backend')!='student' or receipt.get('author_contract')!='dynmeanbo-current-student-v1'
        or not receipt.get('request_sha256') or not receipt.get('model')
        or receipt['model']!=failed_outcome.get('execution_model')):
        raise ValueError('Student author must match the failed current Student identity')
    return 'student'
