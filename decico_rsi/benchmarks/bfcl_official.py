"""Pinned official Python AST judging for original BFCL rows only.

Synthetic typed-intent tasks keep their exact oracle. No model-dependent name
rewriting is needed: this runner exposes original names in its JSON prompt.
"""
from third_party.bfcl_ast.ast_checker import ast_checker, simple_function_checker
from third_party.bfcl_ast.enums import Language
import copy

VERSION = 'bfcl-python-ast-6ea57973c7a6'


def enabled(row):
    return row.get('bfcl_scoring') == VERSION


def assess(row, prediction):
    if not enabled(row) or row.get('answer_kind') != 'allowed_values':
        raise ValueError('Official AST requires a version-bound original BFCL row')
    return ast_checker(row['bfcl_original_tools'],
        [{p['name']: p['arguments']} for p in prediction],
        [{p['name']: p['arguments']} for p in row['expected_calls']],
        Language.PYTHON, row['category'], 'rsi-static-json')


def pair_matches(row, predicted, expected):
    spec = next(t for t in row['bfcl_original_tools'] if t['name'] == expected['name'])
    return simple_function_checker(spec, {predicted['name']: predicted['arguments']},
        {expected['name']: expected['arguments']}, Language.PYTHON, 'rsi-static-json')['valid']


def canonical(row):
    """Decode BFCL's nested dict alternatives rather than copying answer wrappers."""
    definitions = {t['name']: t['parameters'] for t in row['bfcl_original_tools']}
    def choose(choices, spec):
        values = [v for v in choices if v != '']
        if not values:
            return ''
        value = copy.deepcopy(values[0])
        if spec.get('type') == 'dict' and isinstance(value, dict):
            # Official dictionary references wrap every child in alternatives.
            return {k: choose(v, spec.get('properties', {}).get(k, {}))
                    for k, v in value.items() if '' not in v}
        if spec.get('type') in ('array', 'tuple') and spec.get('items', {}).get('type') == 'dict':
            return [{k: choose(v, {}) for k, v in item.items() if '' not in v} for item in value]
        return value
    result = []
    for call in row['expected_calls']:
        definition = definitions[call['name']]
        arguments = {k: choose(choices, definition['properties'][k])
            for k, choices in call['arguments'].items()
            if k in definition['required'] or '' not in choices}
        result.append({'name': call['name'], 'arguments': arguments})
    if not assess(row, result)['valid']:
        raise ValueError('Canonical reference fails the pinned official AST checker')
    return result
