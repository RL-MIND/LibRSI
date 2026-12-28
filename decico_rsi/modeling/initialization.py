"""Immutable, hash-bound starting weights for each logical training attempt."""
from pathlib import Path
from common import file_sha256, read_json

FILES = ('adapter_config.json', 'adapter_model.safetensors')


def mode(training):
    value = training.get('initialization', 'baseline')
    if value not in ('baseline', 'latest_accepted'):
        raise ValueError('training.initialization must be baseline or latest_accepted')
    if 'retrain_from_base' in training:
        raise ValueError('Use training.initialization; legacy retrain_from_base is unsupported')
    return value


def adapter_identity(path):
    root = Path(path).resolve()
    if Path(path).is_symlink() or not root.is_dir():
        raise ValueError('Training parent adapter is missing or symlinked')
    result = {}
    for name in FILES:
        file = root / name
        if file.is_symlink() or not file.is_file():
            raise ValueError('Missing immutable parent adapter file: ' + name)
        result[name] = file_sha256(file)
    return result


def resolve(state, training):
    """The caller passes its formal parent, never a trial/rejected candidate."""
    selected = mode(training)
    path = state.get('adapter_path') if selected == 'latest_accepted' else None
    if path:
        return {'mode': selected, 'source': 'accepted_adapter',
                'model': state['model'], 'adapter_path': str(Path(path).resolve()),
                'adapter_sha256': adapter_identity(path)}
    return {'mode': selected, 'source': 'baseline', 'adapter_path': None,
            'adapter_sha256': None,
            'reason': 'explicit_baseline' if selected == 'baseline' else 'no_adapter_accepted_yet'}


def verify(binding):
    if not isinstance(binding, dict) or binding.get('mode') not in ('baseline', 'latest_accepted'):
        raise ValueError('Invalid initialization binding')
    path = binding.get('adapter_path')
    if path:
        if binding['mode'] != 'latest_accepted' or binding.get('source') != 'accepted_adapter':
            raise ValueError('Only latest_accepted can load a parent adapter')
        if not isinstance(binding.get('adapter_sha256'), dict) or set(binding['adapter_sha256']) != set(FILES):
            raise ValueError('Incomplete initialization hash binding')
    elif binding.get('source') != 'baseline' or binding.get('adapter_sha256') is not None:
        raise ValueError('Invalid baseline initialization binding')
    if path and adapter_identity(path) != binding.get('adapter_sha256'):
        raise ValueError('Accepted parent adapter changed during training')


def attach(base_model, binding, *, rank, alpha, dropout):
    """Continue one LoRA on its immutable base; never stack or merge adapters.

    Optimizer/scheduler state intentionally starts fresh for each RSI trial.
    The saved child contains the full updated LoRA relative to the same base.
    """
    from peft import LoraConfig, PeftModel, get_peft_model
    verify(binding)
    if binding.get('adapter_path'):
        config = read_json(Path(binding['adapter_path']) / 'adapter_config.json')
        actual_base = getattr(base_model.config, '_name_or_path', '')
        parent_base = config.get('base_model_name_or_path')
        if actual_base and (not parent_base or Path(parent_base).resolve() != Path(actual_base).resolve()):
            raise ValueError('Accepted adapter belongs to a different base Student model')
        if (config.get('r') != rank or config.get('lora_alpha') != alpha
                or float(config.get('lora_dropout', 0)) != dropout
                or config.get('bias', 'none') != 'none'
                or config.get('task_type') != 'CAUSAL_LM'
                or set(config.get('target_modules', [])) != {'q_proj','k_proj','v_proj','o_proj'}):
            raise ValueError('Accepted adapter architecture differs from sealed training settings')
        return PeftModel.from_pretrained(base_model, binding['adapter_path'], is_trainable=True)
    return get_peft_model(base_model, LoraConfig(r=rank, lora_alpha=alpha,
        lora_dropout=dropout, bias='none', task_type='CAUSAL_LM',
        target_modules=['q_proj','k_proj','v_proj','o_proj']))
