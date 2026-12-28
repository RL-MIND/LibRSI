"""Read actual local architecture while preserving the requested model identities."""
import hashlib
import json
from pathlib import Path


def validate_weights(model_path, model_name):
    from modeling.student import DEFAULT
    from modeling.teacher import DEFAULT as TEACHER
    expected = {
        DEFAULT: ('qwen3_5_moe', 'qwen3_5_moe_text'),
        TEACHER: ('qwen3_5', 'qwen3_5_text'),
    }
    if model_name not in expected and model_name != 'Qwen3-4B':
        raise ValueError('Unsupported fixed experiment model: ' + str(model_name))
    if model_name == 'Qwen3-4B':
        path=Path(model_path).resolve()/'config.json'; raw=path.read_bytes(); config=json.loads(raw)
        if config.get('model_type')!='qwen3' or config.get('architectures')!=['Qwen3ForCausalLM']: raise ValueError('Qwen3-4B architecture mismatch')
        return {'model':model_name,'model_type':'qwen3','gdn':False,'config_sha256':hashlib.sha256(raw).hexdigest(),'path':str(path),'text_config':{}}
    path = Path(model_path).resolve() / 'config.json'
    raw = path.read_bytes()
    config = json.loads(raw)
    model_type = config.get('model_type')
    if model_type not in expected[model_name]:
        raise ValueError('Actual architecture differs from requested model identity: ' + str(path))
    text = config.get('text_config', config)
    gdn = True
    if gdn and ('linear_attention' not in text.get('layer_types', [])
                or not all(type(text.get(k)) is int and text[k] > 0 for k in (
                    'linear_key_head_dim', 'linear_value_head_dim',
                    'linear_num_key_heads', 'linear_num_value_heads'))):
        raise ValueError('Expected hybrid GDN architecture is missing: ' + str(path))
    return {'model': model_name, 'model_type': model_type, 'gdn': gdn,
            'config_sha256': hashlib.sha256(raw).hexdigest(), 'path': str(path),
            'text_config': {k: text[k] for k in (
                'linear_key_head_dim', 'linear_value_head_dim',
                'linear_num_key_heads', 'linear_num_value_heads') if k in text}}
