"""Metered Teacher + real ToolBench execution, with immutable local receipts."""
import json
import os
import threading
from pathlib import Path

from .toolgrad_core import InvalidGeneration


def cached(directory, request, compute):
    """No silent replay of an interrupted external tool operation."""
    from common import digest, read_json, write_json
    from infra import InspectionRequired
    directory = Path(directory)
    req, out = directory / 'request.json', directory / 'result.json'
    if req.exists():
        saved = read_json(req)
        if saved.get('request') != request or not out.is_file():
            raise InspectionRequired('Changed or interrupted ToolGrad operation: ' + str(directory))
        value = read_json(out)
        if saved.get('result_sha256') != digest(value):
            raise InspectionRequired('ToolGrad operation receipt changed')
        return value
    write_json(req, {'request': request})
    value = compute()
    write_json(out, value)
    write_json(req, {'request': request, 'result_sha256': digest(value)})
    return value


class ToolBenchBackend:
    def __init__(self, *, endpoint='http://127.0.0.1:8080/rapidapi',
                 timeout=30, temperature=0.7, student_state=None):
        self.endpoint, self.timeout, self.temperature = endpoint, timeout, temperature
        self.student_state = student_state
        # DeciCo's phase label is process-scoped. Serialize Teacher completions
        # while allowing independent external tool executions in parallel.
        self._completion_lock = threading.RLock()
        self._usage = {}
        self._rejected = set()

    def totals(self):
        values = list(self._usage.values())
        result = {'llm_calls': len(values), 'llm_rejected_requests': len(self._rejected)}
        for key in ('prompt_tokens', 'completion_tokens'):
            result[key] = sum(v[key] for v in values if isinstance(v.get(key), int))
            result['unknown_' + key + '_calls'] = sum(v.get(key) is None for v in values)
        return result

    def complete(self, stage, instruction, payload, directory, seed):
        from common import write_json
        from controller.call_meter import phase
        from modeling import client
        messages = [{'role': 'system', 'content': instruction},
                    {'role': 'user', 'content': json.dumps(payload, ensure_ascii=False)}]
        model = self.student_state['model'] if self.student_state is not None else client.DATA_MODEL
        request = {'model': model, 'proposer_backend': 'student' if self.student_state is not None else 'teacher', 'messages': messages,
                   'temperature': self.temperature, 'seed': seed, 'stage': stage}
        def invoke():
            from modeling.episode_budget import episode_budget
            import time
            from functools import partial
            if self.student_state is not None:
                client.ensure_served(model, self.student_state.get('adapter_path'))
                send = partial(client.chat, model=model)
            else:
                client.assert_teacher_served(model)
                send = partial(client.data_chat, model=model)
            attempts = []
            for attempt in range(2):
                attempt_seed = seed + attempt * 1000003
                try:
                    # Start the clock after waiting for other Teacher work. The
                    # transport closes the stream and confirms server drain.
                    with self._completion_lock, phase('toolgrad-' + stage):
                        with episode_budget({'seconds': 180, 'output_chars': 16384}):
                            message, usage, sha = send(messages, temperature=self.temperature,
                                seed=attempt_seed, response_format={'type': 'json_object'})
                except (client.ContextTooLongError, client.EpisodeTerminationError) as exc:
                    failure = {'type': type(exc).__name__, 'message': str(exc),
                               'details': getattr(exc, 'details', {})}
                    attempts.append({'seed': attempt_seed, 'failure': failure, 'usage': {}})
                    write_json(Path(directory) / 'attempts.json', attempts)
                    # Only confirmed, cancelled inference is retried. Context
                    # overflow cannot improve with another identical prompt.
                    if isinstance(exc, client.ContextTooLongError) or attempt == 1:
                        return {'failure': failure, 'usage': {}, 'attempts': attempts}
                    time.sleep(1)
                    continue
                attempts.append({'seed': attempt_seed, 'usage': usage, 'request_sha256': sha})
                write_json(Path(directory) / 'attempts.json', attempts)
                return {'message': message, 'usage': usage, 'request_sha256': sha, 'attempts': attempts}
        result = cached(directory, request, invoke)
        with self._completion_lock:
            for index, attempt in enumerate(result.get('attempts', [])[:-1]):
                self._usage[str(Path(directory).resolve()) + ':retry:' + str(index)] = attempt['usage']
        if 'failure' in result:
            with self._completion_lock:
                self._rejected.add(str(Path(directory).resolve()))
                if result['failure']['type'] != 'ContextTooLongError':
                    self._usage[str(Path(directory).resolve())] = result.get('usage', {})
            raise InvalidGeneration('ToolGrad generation rejected: ' + result['failure']['type'])
        with self._completion_lock:
            self._usage[str(Path(directory).resolve())] = result['usage']
        if result['usage'].get('finish_reason') != 'stop':
            raise InvalidGeneration('Incomplete ToolGrad ' + stage + ' generation')
        try:
            value = json.loads(result['message'].get('content') or '')
        except (ValueError, TypeError) as exc:
            raise InvalidGeneration('Non-JSON ToolGrad ' + stage + ' generation') from exc
        if not isinstance(value, dict):
            raise InvalidGeneration('ToolGrad response must be a JSON object')
        return value

    def execute(self, tool, arguments, directory):
        import httpx
        route = tool['route']
        request = {'endpoint': self.endpoint, 'route': route, 'arguments': arguments}
        def invoke():
            key = os.environ.get('TOOLBENCH_KEY')
            if not key:
                raise RuntimeError('ToolGrad requires TOOLBENCH_KEY for actual API execution')
            payload = {**route, 'tool_input': arguments, 'strip': '', 'toolbench_key': key}
            # Authentication material is deliberately absent from all receipts.
            with httpx.Client(timeout=self.timeout) as session:
                response = session.post(self.endpoint, headers={'toolbench_key': key}, json=payload)
                # A global authorization/rate-limit/outage is not a bad sample.
                if response.status_code in (401, 403, 429) or response.status_code >= 500:
                    raise RuntimeError('ToolBench infrastructure HTTP ' + str(response.status_code))
                if response.status_code >= 400:
                    return {'error': 'HTTP ' + str(response.status_code), 'response': None}
                return response.json()
        return cached(directory, request, invoke)


def load_catalog(path, expected_sha256):
    from common import file_sha256, read_json
    from jsonschema import Draft7Validator
    if file_sha256(path) != expected_sha256:
        raise ValueError('ToolGrad catalog differs from its configured SHA256')
    doc = read_json(path)
    if doc.get('format') != 'toolgrad-catalog-v1' or doc.get('source') != 'ToolBench':
        raise ValueError('Expected independent ToolBench catalog')
    names = set()
    for tool in doc['tools']:
        fn = tool['schema']['function']
        name = fn['name']
        import re
        if not isinstance(name, str) or not re.fullmatch(r'[a-zA-Z_][a-zA-Z0-9_]{0,63}', name) or name in names:
            raise ValueError('ToolGrad API names must be unique OpenAI-compatible identifiers')
        names.add(name)
        if set(tool['route']) != {'category', 'tool_name', 'api_name'}:
            raise ValueError('Invalid ToolBench route')
        if not tool.get('family') or any(not isinstance(v, str) or not v for v in tool['route'].values()):
            raise ValueError('Invalid tool family or API route')
        Draft7Validator.check_schema(fn['parameters'])
    if not names:
        raise ValueError('Empty ToolGrad API catalog')
    return doc


def embed_tools(texts, model_name, revision):
    """MiniLM sentence embeddings using the already-installed training runtime.

    Mean pooling + L2 normalization matches the default MiniLM model card.
    Assets must be prepared locally; a run never installs dependencies/downloads.
    """
    import torch
    from transformers import AutoModel, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision, local_files_only=True)
    model = AutoModel.from_pretrained(model_name, revision=revision, local_files_only=True).to('cpu').eval()
    vectors = []
    with torch.inference_mode():
        for start in range(0, len(texts), 32):
            inputs = tokenizer(texts[start:start+32], padding=True, truncation=True,
                               max_length=256, return_tensors='pt')
            hidden = model(**inputs).last_hidden_state
            mask = inputs['attention_mask'].unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
            vectors.append(torch.nn.functional.normalize(pooled, p=2, dim=1).cpu())
    return torch.cat(vectors).numpy()


def rank_distractors(catalog, positive_names, *, mode, seed, embedding_model, embedding_revision, cache=None):
    import random
    names = [t['schema']['function']['name'] for t in catalog]
    candidates = [n for n in names if n not in positive_names]
    if mode == 'random':
        random.Random(seed).shuffle(candidates)
        return candidates
    # CPU embeddings cannot steal an experiment's GPU. No silent random fallback.
    import numpy as np
    from common import digest
    cache = {} if cache is None else cache
    key = digest([catalog, embedding_model, embedding_revision])
    if key not in cache:
        texts = [json.dumps(t['schema']['function'], ensure_ascii=False, sort_keys=True) for t in catalog]
        cache[key] = embed_tools(texts, embedding_model, embedding_revision)
    vectors = cache[key]
    positives = [names.index(n) for n in positive_names]
    scores = np.max(vectors @ vectors[positives].T, axis=1)
    return sorted(candidates, key=lambda n: (-float(scores[names.index(n)]), n))
