"""Explicit builtins plus repository-local module:Class extension points."""
import importlib
import inspect
from pathlib import Path
from .api import Selector, Operator
from .config import composition

BUILTINS = {
    'spin_model': 'librsi.operators.spin:SPINModel',
    'model_only': 'librsi.selectors.simple:ModelOnlySelector',
    'harness_only': 'librsi.selectors.simple:HarnessOnlySelector',
    'ace_harness': 'librsi.operators.ace:ACEHarness',
    'decico': 'librsi.selectors.decico:DeciCoSelector',
    'random': 'librsi.selectors.simple:RandomSelector',
    'fixed_order': 'librsi.selectors.simple:FixedOrderSelector',
    'decico_data': 'librsi.operators.decico:DeciCoData',
    'rerest_data': 'librsi.operators.rerest:ReReSTData',
    'toolgrad_data': 'librsi.operators.toolgrad:ToolGradData',
    'decico_harness': 'librsi.operators.decico:DeciCoHarness',
    'decico_model': 'librsi.operators.decico:DeciCoModel',
    'llambo_model': 'librsi.operators.llambo:LLAMBOModel',
    'instruction_harness': 'librsi.operators.instruction:InstructionHarness',
    'gepa_harness': 'librsi.operators.gepa:GEPAHarness',
    'metarsi_harness': 'librsi.operators.metarsi:MetaRSIHarness',
}


def build(spec, kind):
    target = BUILTINS.get(spec['name'], spec['name'])
    if ':' not in target:
        raise ValueError('Unknown component: ' + spec['name'])
    module, name = target.split(':', 1)
    if not module.startswith('librsi.'):
        raise ValueError('Plugins must live under librsi/ so prepared runs seal their source')
    cls = getattr(importlib.import_module(module), name)
    if not inspect.isclass(cls) or not issubclass(cls, Selector if kind == 'selector' else Operator):
        raise ValueError('Incorrect component interface: ' + target)
    source = Path(inspect.getfile(cls)).resolve()
    if not source.is_relative_to(Path(__file__).resolve().parent):
        raise ValueError('Component source escapes the sealed package')
    obj = cls(**spec.get('params', {}))
    if kind != 'selector' and obj.kind != kind:
        raise ValueError(f'{target} cannot occupy the {kind} slot')
    return obj


def validate(config):
    cfg = composition(config)
    build(cfg['selector'], 'selector')
    for kind, spec in cfg['operators'].items():
        component = build(spec, kind)
        profile = config.get('bfcl_only')
        if kind == 'data' and profile and getattr(component, 'backend', None) == 'bfcl':
            if not any(category.startswith('multi_turn_') for category in profile['categories']):
                raise ValueError('ToolGrad-BFCL requires multi-turn Improve simulator scenarios; '
                                 'it is unavailable in the single-turn BFCL profile. '
                                 'Use the ToolBench backend with an explicit catalog and API key.')
    return cfg

