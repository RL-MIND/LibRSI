"""Seal the original Teacher identity independently of Student choice."""
import copy
import json
import os
from pathlib import Path

DEFAULT = 'Qwen3.8-27B'


def validate(config):
    from modeling.single_model import enabled, validate as validate_single
    if enabled(config):
        validate_single(config)
        return None
    teacher = config.get('teacher')
    if not isinstance(teacher, dict) or set(teacher) != {'name', 'path'}:
        raise ValueError('Teacher requires exactly name and path; prepare a new campaign with the original models')
    if teacher['name'] != DEFAULT:
        raise ValueError('This release requires Teacher ' + DEFAULT)
    if not isinstance(teacher['path'], str) or not Path(teacher['path']).is_absolute():
        raise ValueError('Teacher model path must be absolute')
    if (config['data_service']['model'] != teacher['name']
            or config['serving_requirements']['teacher']['model'] != teacher['name']):
        raise ValueError('Teacher selection and serving model identity differ')
    if config['data_service'].get('chat_template_kwargs') != {'enable_thinking': False}:
        raise ValueError('Teacher must use the sealed non-thinking chat template')
    return teacher


def configure(config, *, models_root=None, model_path=None):
    from modeling.student import MODELS_ROOT
    result = copy.deepcopy(config)
    previous = validate(result)
    if previous is None:
        if model_path is not None:
            raise ValueError('Teacher weights are forbidden in student_only mode')
        result.pop('teacher', None)
        result.pop('data_service', None)
        result['serving_requirements'].pop('teacher', None)
        return result
    root = models_root
    path = model_path if model_path is not None else (
        str(Path(root or MODELS_ROOT) / DEFAULT) if root else previous['path'])
    if not Path(path).is_absolute():
        raise ValueError('Teacher model path/root must be absolute')
    result['teacher'] = {'name': DEFAULT, 'path': str(Path(path).resolve())}
    validate(result)
    return result


def bind_environment(config):
    teacher = validate(config)
    if teacher is None:
        os.environ['DECICO_RSI_STUDENT_ONLY'] = '1'
        os.environ['DECICO_RSI_DATA_MODEL'] = config['student']['name']
        os.environ['DECICO_RSI_DATA_API_BASE'] = os.environ.get('DECICO_RSI_API_BASE', 'http://127.0.0.1:5050/v1')
        return None
    os.environ.pop('DECICO_RSI_STUDENT_ONLY', None)
    os.environ['DECICO_RSI_DATA_MODEL'] = teacher['name']
    os.environ['DECICO_RSI_DATA_API_BASE'] = config['data_service']['api_base']
    os.environ['DECICO_RSI_DATA_CHAT_TEMPLATE_KWARGS'] = json.dumps(
        config['data_service']['chat_template_kwargs'])
    return teacher
