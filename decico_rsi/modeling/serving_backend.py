"""Precommitted GDN implementation choices; model identities never change."""
import copy
from pathlib import Path

VERSION = '0.17.1'
MODES = ('original', 'fla')


def validate(config):
    setting = config.get('serving_backend')
    if (not isinstance(setting, dict) or set(setting) != {
            'version', 'vllm_version', 'student_gdn_prefill', 'teacher_gdn_prefill', 'receipt_dirs'}
            or setting['version'] != 1 or setting['vllm_version'] != VERSION):
        raise ValueError('Explicit vLLM 0.17.1 serving_backend contract required')
    for role in ('student', 'teacher'):
        if setting[role + '_gdn_prefill'] not in MODES:
            raise ValueError('GDN backend must be original or fla')
    paths = setting['receipt_dirs']
    if not isinstance(paths, dict) or not set(paths) <= {'student', 'teacher'}:
        raise ValueError('Invalid backend receipt directories')
    if any(not isinstance(p, str) or not Path(p).is_absolute() for p in paths.values()):
        raise ValueError('Backend receipt directories must be absolute')
    return setting


def configure(config, *, student=None, teacher=None):
    result = copy.deepcopy(config)
    setting = validate(result)
    if student is not None: setting['student_gdn_prefill'] = student
    if teacher is not None: setting['teacher_gdn_prefill'] = teacher
    validate(result)
    return result


def bind_environment(config):
    import os
    setting = validate(config)
    os.environ['DECICO_RSI_STUDENT_GDN_BACKEND'] = setting['student_gdn_prefill']
    os.environ['DECICO_RSI_TEACHER_GDN_BACKEND'] = setting['teacher_gdn_prefill']
