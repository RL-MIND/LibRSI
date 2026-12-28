"""Explicit same-Student proposal routing; external Teacher route stays guarded."""
from functools import partial

def bind(context):
    from modeling import client
    if context.config.get('inference_mode') == 'student_only':
        if context.config.get('teacher') or context.config.get('data_service'):
            raise ValueError('student_only proposal context declares an auxiliary model')
        state = context.state
        client.ensure_served(state['model'], state.get('adapter_path'))
        return state['model'], partial(client.chat, model=state['model']), 'student'
    client.assert_teacher_served(client.DATA_MODEL)
    return client.DATA_MODEL, partial(client.data_chat, model=client.DATA_MODEL), 'teacher'
