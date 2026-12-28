"""Small, explicit composition config; legacy experiment parameters remain intact."""
from pathlib import Path
import copy
import json

KINDS = ('data', 'harness', 'model')
DEFAULTS = {'version': 1, 'selector': {'name': 'decico', 'params': {}},
            'operators': {k: {'name': 'decico_' + k, 'params': {}} for k in KINDS}}


def composition(config):
    raw = config.get('librsi', {})
    if not isinstance(raw, dict) or set(raw) - set(DEFAULTS):
        raise ValueError('Unknown librsi composition fields')
    value = merge(DEFAULTS, raw)
    if type(value['version']) is not int or value['version'] != 1:
        raise ValueError('librsi.version must be 1')
    if set(value['operators']) != set(KINDS):
        raise ValueError('Configure exactly data, harness and model slots')
    for spec in [value['selector'], *value['operators'].values()]:
        if isinstance(spec, dict):
            spec.setdefault('params', {})
        if (not isinstance(spec, dict) or set(spec) - {'name', 'params'}
                or not isinstance(spec.get('name'), str) or not spec['name']
                or not isinstance(spec.get('params'), dict)):
            raise ValueError('Component requires name and optional params object')
    return value


def merge(base, override):
    result = copy.deepcopy(base)
    for key, value in override.items():
        # Switching implementation never inherits another implementation's params.
        if (isinstance(value, dict) and isinstance(result.get(key), dict)
                and not ('name' in value and value['name'] != result[key].get('name'))):
            result[key] = merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def load(path, _seen=()):
    path = Path(path).resolve()
    if path in _seen:
        raise ValueError('Cyclic base configuration')
    if path.suffix.lower() == '.json':
        value = json.loads(path.read_text(encoding='utf-8'))
    else:
        import yaml
        value = yaml.safe_load(path.read_text(encoding='utf-8'))
    if not isinstance(value, dict):
        raise ValueError('Configuration must be an object')
    base = value.pop('base', None)
    if base is not None:
        if not isinstance(base, str):
            raise ValueError('base must be a relative or absolute configuration path')
        value = merge(load(path.parent / base, (*_seen, path)), value)
    value['librsi'] = composition(value)
    return value

