"""Student-only completion binding, isolated from shared Services defaults."""
from pathlib import Path


def role_response_format(role):
    """Move the existing finite role schema to decoding, not a token-budget cut."""
    def string(n): return {'type':'string','minLength':1,'maxLength':n}
    def obj(properties): return {'type':'object','properties':properties,'required':list(properties),'additionalProperties':False}
    if role == 'judge':
        schema = obj({'status':{'type':'string','enum':['success','failure']},'reason':string(4000)})
    elif role == 'extract':
        item=obj({'title':string(200),'description':string(600),'content':string(2400)})
        schema=obj({'items':{'type':'array','minItems':1,'maxItems':3,'items':item}})
    else: raise ValueError('Unknown ReasoningBank role')
    return {'type':'json_schema','json_schema':{'name':'reasoningbank_'+role,'strict':True,'schema':schema}}


class StudentMemoryServices:
    def __init__(self, context):
        self.context = context

    def complete(self, prompt, directory, *, role, seed):
        from common import write_json
        from controller.call_meter import phase
        from modeling import client
        if role not in ('judge', 'extract'):
            raise ValueError('Unknown ReasoningBank role')
        state = self.context.state
        messages = [{'role': 'user', 'content': prompt}]
        request = dict(messages=messages, role=role, backend='student',
                       model=state['model'], adapter_path=state.get('adapter_path'), seed=seed)
        write_json(Path(directory) / 'request.json', request)
        client.ensure_served(state['model'], state.get('adapter_path'))
        try:
            with phase('reasoningbank-' + role):
                message, usage, checksum = client.chat(messages, model=state['model'],
                    temperature=0, seed=seed, response_format=role_response_format(role))
        except Exception as exc:
            from modeling.generation_failure import terminal
            failure = terminal(exc)
            if failure is None:raise
            value = {'generation_failure': failure}
            write_json(Path(directory) / 'generation-failure.json', value)
            return value
        write_json(Path(directory) / 'response.json', dict(**request, response=message,
                   usage=usage, request_sha256=checksum))
        text = message.get('content')
        if usage.get('finish_reason') != 'stop' or not isinstance(text, str) or not text.strip():
            exc = client.StructuredGenerationError('Incomplete ReasoningBank ' + role, [message])
            from modeling.generation_failure import terminal
            failure = terminal(exc)
            if failure is None:raise exc
            value = {'generation_failure': failure}
            write_json(Path(directory) / 'generation-failure.json', value)
            return value
        return text
