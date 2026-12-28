"""Real forward probes using handwritten inputs, never benchmark partitions."""
import json
import time

import httpx

from common import write_json
from modeling import client


def check_generation(config, output):
    """Run two forwards per role; fail closed on HTTP, truncation or bad format.

    Requests use the production clients/templates and enter their call ledger.
    They are operational probes, never training samples or selection scores.
    """
    from benchmarks.runtime import prompt
    from benchmarks.scoring import response_calls, value_valid
    tools = [{'type': 'function', 'function': {
        'name': 'service_probe_echo', 'description': 'Echo the requested text.',
        'parameters': {'type': 'object', 'properties': {'text': {'type': 'string'}},
                       'required': ['text'], 'additionalProperties': False}}}]
    student_messages = prompt({'tools': tools, 'messages': [
        {'role': 'user', 'content': 'Call service_probe_echo with text equal to hello.'}]})
    teacher_messages = [
        {'role': 'system', 'content': 'Reply with only a JSON object, without Markdown.'},
        {'role': 'user', 'content': 'Return {"ready":true}.'}]
    report = {'status': 'running', 'input_source': 'handwritten_service_probe_v1',
              'benchmark_rows_read': 0, 'used_for_learning_or_selection': False,
              'training_or_lora_tested': False, 'roles': {}, 'started_at': time.time()}
    role = None
    try:
        from modeling.serving_backend import validate as validate_backend
        role = 'backend_evidence'
        roles = set(config['serving_requirements'])
        if set(validate_backend(config)['receipt_dirs']) != roles:
            raise ValueError('Declare both backend receipt directories in lanes before prepare')
        from modeling.architecture import validate_weights
        from pathlib import Path
        report['local_architecture'] = {}
        for role in sorted(roles):
            selected = config[role]
            report['local_architecture'][role] = (
                validate_weights(selected['path'], selected['name'])
                if Path(selected['path']).is_dir() else {
                    'status': 'not_checked', 'reason': 'Weights are not visible on this client host'})
        for role, send, messages in (
                ('student', client.chat, student_messages),
                ('teacher', client.data_chat, teacher_messages)):
            if role not in roles:
                continue
            observations = report['roles'][role] = []
            for repeat in range(2):
                from controller.call_meter import phase
                from modeling.reliability_protocol import probe_observation, probe_quality
                with phase('service_preflight'):
                    observation = probe_observation(report, lambda:send(messages, seed=19001 + repeat, temperature=0.0))
                if observation is None:continue
                message, usage, request_sha = observation
                if usage.get('finish_reason') in ('length', 'content_filter'):
                    raise client.ServiceIdentityError(role + ' probe was truncated or filtered')
                if role == 'student':
                    def check_answer():
                        calls = response_calls(message)
                        if (len(calls) != 1 or calls[0]['name'] != 'service_probe_echo'
                                or not value_valid(calls[0]['arguments'], tools[0]['function']['parameters'])):
                            raise ValueError('Student probe returned an incorrect call')
                    probe_quality(report, check_answer)
                else:
                    value = json.loads(message.get('content') or '')
                    if not isinstance(value, dict) or value.get('ready') is not True:
                        raise client.ServiceIdentityError('Teacher probe returned an invalid JSON object')
                observations.append({'repeat': repeat, 'request_sha256': request_sha,
                                     'response': message, 'usage': usage})
        from modeling.backend_receipts import verify
        role = 'backend_evidence'
        report['backend_evidence'] = verify(config)
        from modeling.reliability_protocol import check_complex_service
        report['complex_service_preflight'] = check_complex_service(output)
        report['status'] = 'passed'
    except Exception as exc:
        report.update(status='failed', failed_role=role,
                      error_type=type(exc).__name__, error=str(exc)[:1200])
        raise client.ServiceIdentityError(
            'Live service preflight failed for ' + str(role) + ': ' + str(exc)) from exc
    finally:
        report['finished_at'] = time.time()
        write_json(output, report)
    return report


def run(config, output):
    """Standalone check: identity/capacity followed by actual generation."""
    if config.get('data_service'):
        client.configure_teacher(config['data_service'])
    try:
        profile = client.verify_serving_profile(config['serving_requirements'])
    except (httpx.HTTPError, client.ServiceIdentityError, ValueError) as exc:
        write_json(output, {'status': 'failed', 'phase': 'identity',
            'error_type': type(exc).__name__, 'error': str(exc)[:1200],
            'benchmark_rows_read': 0, 'used_for_learning_or_selection': False})
        raise
    report = check_generation(config, output)
    report['serving_profile'] = profile
    write_json(output, report)
    return report
