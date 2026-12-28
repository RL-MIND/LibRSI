"""Explicit training-only interpreter; keep the inference dependency stack intact."""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess

ENV='DECICO_RSI_TRAIN_BACKEND_V1'
PACKAGES={'transformers','torch','peft','flash-linear-attention','causal-conv1d'}
PROBE='''import importlib.metadata,json,sys
from transformers import AutoConfig
from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING_NAMES
config=AutoConfig.from_pretrained(sys.argv[1],local_files_only=True)
print(json.dumps({'packages':{n:importlib.metadata.version(n) for n in sys.argv[2:]},
 'model_type':config.model_type,'causal_lm_class':MODEL_FOR_CAUSAL_LM_MAPPING_NAMES.get(config.model_type),
 'python':sys.executable}))
'''


def validate(value):
    if (not isinstance(value,dict) or set(value)!={'version','python','packages','smoke_report','smoke_sha256','model_config_sha256'}
        or value['version']!=1 or type(value['version']) is not int
        or not isinstance(value['python'],str) or not Path(value['python']).is_absolute()
        or not Path(value['python']).is_file() or not isinstance(value.get('packages'),dict)
        or set(value['packages'])!=PACKAGES
        or any(not isinstance(v,str) or not v for v in value['packages'].values())
        or not isinstance(value['smoke_report'],str) or not Path(value['smoke_report']).is_absolute()
        or any(not isinstance(value[k],str) or len(value[k])!=64 for k in ('smoke_sha256','model_config_sha256'))):
        raise ValueError('Invalid explicit training backend contract')
    return value


def inspect_backend(python,model_path):
    # Keep the venv interpreter symlink path: resolving it would lose its packages.
    args=[python,'-B','-c',PROBE,str(model_path),*sorted(PACKAGES)]
    result=subprocess.run(args,text=True,capture_output=True,timeout=90,
        env={**os.environ,'CUDA_VISIBLE_DEVICES':'','PYTHONDONTWRITEBYTECODE':'1'})
    if result.returncode:raise ValueError('Training dependency probe failed: '+result.stderr[-1200:])
    value=json.loads(result.stdout.strip().splitlines()[-1])
    if value['causal_lm_class']!='Qwen3_5MoeForCausalLM' or value['model_type']!='qwen3_5_moe':
        raise ValueError('Training interpreter does not support the actual Student architecture')
    return value


def bind(config):
    value=config.get('training_backend')
    if value is None:
        os.environ.pop(ENV,None);return
    value=validate(value)
    report=Path(value['smoke_report']);raw=report.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=value['smoke_sha256']:raise ValueError('Training smoke evidence changed')
    smoke=json.loads(raw)
    if (smoke.get('status')!='passed' or smoke.get('model')!=config['student']['name']
        or smoke.get('benchmark_rows_read')!=0 or smoke.get('used_for_learning_or_selection') is not False
        or smoke.get('loading_info',{}).get('missing_keys')!=0 or not smoke.get('updated_parameter_tensors')
        or smoke.get('loss_implementation')!='chunked-completion-ce-v1'):
        raise ValueError('Training backend lacks a completed same-Student LoRA update proof')
    selected=Path(config['student']['path'])
    if hashlib.sha256((selected/'config.json').read_bytes()).hexdigest()!=value['model_config_sha256']:
        raise ValueError('Training backend Student config identity changed')
    observed=inspect_backend(value['python'],selected)
    if observed['packages']!=value['packages']:raise ValueError('Training dependency versions drifted')
    os.environ['DECICO_RSI_TRAIN_PY']=value['python']
    os.environ[ENV]=json.dumps(value,sort_keys=True)


def verify_active():
    raw=os.environ.get(ENV)
    if not raw:return None
    value=validate(json.loads(raw))
    observed={name:importlib.metadata.version(name) for name in sorted(PACKAGES)}
    if observed!=value['packages']:raise ValueError('Trainer is executing under the wrong dependency environment')
    from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe
    if not modeling_qwen3_5_moe.is_fast_path_available:
        raise ValueError('Training requires the verified differentiable GDN/causal-conv kernels')
    return {'packages':observed,'python':__import__('sys').executable}
