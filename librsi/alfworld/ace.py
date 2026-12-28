"""Native observation bindings; ACE's grow/refine algorithm remains shared with BFCL."""
import json
from pathlib import Path

from .campaign import bootstrap
bootstrap()
from librsi.operators.ace import ACEHarness
from .evaluation import OpenAICompletion
from .io import read, write
from .reasoningbank import visible


class ALFWorldACE(ACEHarness):
    domain = 'alfworld'

    def __init__(self, **kwargs):
        kwargs.setdefault('use_ground_truth', False)
        super().__init__(**kwargs)
        if (self.params['use_ground_truth'] or self.params['reflector'] != 'student'
                or self.params['curator'] != 'student' or self.params['semantic_dedup']):
            raise ValueError('ALFWorld ACE uses visible feedback and Student roles, without expert answers or embeddings')

    def question_text(self, row, result):
        return json.dumps({'task_observation': visible(result)['initial_observation']}, ensure_ascii=False)

    def execution_trace(self, result):
        return json.dumps(visible(result), ensure_ascii=False)


def complete(services, prompt, directory, *, role, backend, seed):
    if backend != 'student' or role not in ('usage', 'reflector', 'curator', 'refinement'):
        raise ValueError('Invalid ALFWorld ACE role/backend')
    if services.round_proposals >= services.config['max_proposal_calls']:
        raise RuntimeError('ACE role-call budget exhausted; no candidate promotion')
    services.round_proposals += 1
    meter = services.costs
    for key in ('model_calls', 'proposal_calls', 'ace_role_calls'):
        meter[key] = meter.get(key, 0) + 1
    services.flush()
    client = OpenAICompletion(services.api_base, services.model,
        services.config['execution']['request_timeout'], max_output_tokens=8192)
    try:
        message, usage, request_sha = client([{'role': 'user', 'content': prompt}], seed=seed,
            temperature=0, directory=directory, timeout=services.config['execution']['request_timeout'],
            response_format={'type': 'json_object'})
        for field, key in (('prompt_tokens', 'input_tokens'), ('completion_tokens', 'output_tokens')):
            value = usage.get(field)
            if type(value) is int and value >= 0:
                meter[key] += value
            else:
                meter['usage_complete'] = False
        write(Path(directory) / 'completion.json', {'message': message, 'usage': usage,
            'request_sha256': request_sha, 'role': role, 'backend': backend, 'model': services.model})
    except Exception:
        meter['usage_complete'] = False
        raise
    finally:
        services.flush()
        client.close()
    if usage.get('finish_reason') != 'stop' or not isinstance(message.get('content'), str) or not message['content'].strip():
        from modeling.client import StructuredGenerationError
        raise StructuredGenerationError('Incomplete ALFWorld ACE role output', [message])
    return message['content']


def token_count(text):
    import os
    from project_paths import RUNTIME_ROOT
    import tiktoken
    os.environ.setdefault('TIKTOKEN_CACHE_DIR', str(Path(RUNTIME_ROOT) / 'cache/tiktoken'))
    return len(tiktoken.get_encoding('cl100k_base').encode(text))
