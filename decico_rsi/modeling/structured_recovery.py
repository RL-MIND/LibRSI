"""Opt-in recovery of fully received but malformed BFCL drafts.

Never repairs answer bytes, changes tools, reads labels, or retries ambiguous I/O.
"""
import json
import os

ENV = 'DECICO_RSI_STRUCTURED_RECOVERY_V1'
SETTINGS = {'version': 1, 'max_repairs': 2, 'exhaustion': 'task_failure'}


def bind(config):
    value = config.get('structured_output_recovery')
    if value is None:
        os.environ.pop(ENV, None)
        return
    if (value != SETTINGS or type(value.get('version')) is not int
            or type(value.get('max_repairs')) is not int
            or config.get('inference_mode') != 'student_only'
            or config.get('service_reliability', {}).get('version') != 2
            or config.get('episode_failure_policy') != 'task_failure'):
        raise ValueError('Invalid explicit structured output recovery protocol')
    os.environ[ENV] = json.dumps(value, sort_keys=True)


def enabled(payload):
    fmt = payload.get('response_format') or {}
    return (bool(os.environ.get(ENV)) and fmt.get('type') == 'json_schema'
            and fmt.get('json_schema', {}).get('name') == 'bfcl_agent_step_v2'
            and not payload.get('tools'))


def invalid_draft(payload, message):
    if not enabled(payload):
        return None
    from infra import InspectionRequired
    from modeling.reliability_protocol import validate_response
    try:
        validate_response(payload, message)
    except InspectionRequired as exc:
        # validate_response can wrap import/internal exceptions. Only actual
        # JSON/schema validation errors are agent-format failures.
        from jsonschema import ValidationError
        if not isinstance(exc.__cause__, (ValueError, ValidationError)):
            raise
        return {'version': 'structured-output-recovery-v1',
                'kind': 'invalid_structured_output',
                'validation_error_type': type(exc.__cause__).__name__,
                'environment_action_executed': False}
    return None


def guidance(payload):
    if not enabled(payload):
        return ''
    return ('\n<structured_output_repair>Return a complete JSON value matching '
            'the supplied response schema. Close every string, array and object. '
            'Do not copy tool observations or control tokens. Use only the '
            'original conversation and available tools; do not invent missing '
            'information. No action from the unsent draft was executed.'
            '</structured_output_repair>')
