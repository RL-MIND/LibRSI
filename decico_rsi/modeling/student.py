"""Student profiles and early binding before modules import model constants."""
import copy
import json
import os
from pathlib import Path
import sys

MODELS_ROOT = '/models'
DEFAULT = 'Qwen3.5-35B-A3B'
PROFILES = {
    'Qwen3-4B': {'gpu_min_free_mb':60000, 'replica_min_free_mb':76000, 'tool_call_parser':'hermes', 'language_model_only':True},
    DEFAULT: {'gpu_min_free_mb':60000, 'replica_min_free_mb':76000,
              'tool_call_parser':'qwen3_coder', 'language_model_only':True},
}


def validate(config):
    student = config.get('student')
    if not isinstance(student,dict) or set(student) != {'name','path'}:
        raise ValueError('Student requires exactly name and path')
    if student['name'] not in PROFILES:
        raise ValueError('Unsupported Student model: '+str(student['name']))
    path = student['path']
    if not isinstance(path,str) or not path.strip() or not Path(path).is_absolute():
        raise ValueError('Student model path must be absolute')
    if config['serving_requirements']['student']['model'] != student['name']:
        raise ValueError('Student selection and serving model identity differ')
    return student


def configure(config, *, name=None, models_root=None, model_path=None):
    """Override selection before sealing. Teacher and learning rules stay intact."""
    result = copy.deepcopy(config)
    previous = result.get('student', {})
    chosen = name or previous.get('name', DEFAULT)
    if chosen not in PROFILES:
        raise ValueError('Unsupported Student model: '+str(chosen))
    root = models_root or os.environ.get('DECICO_RSI_MODELS_ROOT') or MODELS_ROOT
    if model_path is not None:
        path = model_path
    elif name is not None or models_root is not None or not previous:
        path = str(Path(root)/chosen)
    else:
        path = previous['path']
    if not Path(path).is_absolute():
        raise ValueError('Student model path/root must be absolute')
    result['student'] = {'name':chosen,'path':str(Path(path).resolve())}
    result['serving_requirements']['student']['model'] = chosen
    if chosen != previous.get('name',DEFAULT):
        result['training']['gpu_min_free_mb'] = PROFILES[chosen]['gpu_min_free_mb']
        result['parallel_evaluation']['min_free_memory_mb'] = PROFILES[chosen]['replica_min_free_mb']
    validate(result)
    return result


def environment_selection():
    """Legacy shell overrides remain usable for explicit service commands."""
    name = os.environ.get('DECICO_RSI_MODEL_NAME') or os.environ.get('DECICO_RSI_STUDENT_MODEL')
    raw = os.environ.get('DECICO_RSI_BASE_MODEL')
    name = name or (Path(raw).name if raw else DEFAULT)
    path = raw or str(Path(os.environ.get('DECICO_RSI_MODELS_ROOT',MODELS_ROOT))/name)
    return {'name':name,'path':str(Path(path).resolve())}


def bind_environment(config):
    from modeling.reliability_protocol import bind as bind_reliability
    bind_reliability(config)
    from modeling.training_backend import bind as bind_training_backend
    bind_training_backend(config)
    student = validate(config)
    os.environ['DECICO_RSI_MODEL_NAME'] = student['name']
    os.environ['DECICO_RSI_BASE_MODEL'] = student['path']
    os.environ['DECICO_RSI_STUDENT_MODEL'] = student['name']
    from modeling.teacher import bind_environment as bind_teacher
    from modeling.serving_backend import bind_environment as bind_backend
    bind_teacher(config)
    bind_backend(config)
    return student


def _argument(flag, argv):
    for i,arg in enumerate(argv):
        if arg.startswith(flag+'='):return arg.split('=',1)[1]
        if arg==flag and i+1<len(argv):return argv[i+1]
    return None


def bootstrap_cli(argv=None):
    """Read a sealed config before importing common/client/trainer constants."""
    argv = list(sys.argv[1:] if argv is None else argv)
    path = _argument('--config',argv)
    campaign = _argument('--campaign',argv)
    if path is None and campaign:path = str(Path(campaign)/'config.json')
    if path:
        config = json.loads(Path(path).read_text())
        if config.get('bfcl_only'):bind_environment(config)


def assert_runtime(config):
    if not config.get('bfcl_only'):return
    selected = validate(config)
    from common import BASE_MODEL,BASE_MODEL_NAME
    if BASE_MODEL_NAME != selected['name'] or Path(BASE_MODEL).resolve() != Path(selected['path']).resolve():
        raise ValueError('Runtime Student differs from sealed config; restart through the campaign CLI')
