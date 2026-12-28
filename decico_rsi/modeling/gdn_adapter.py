"""Narrow, process-local prefill adapter for the pinned vLLM 0.17.1 class.

No installed files or model weights are edited. Decode and all other operators
retain their existing implementations. No automatic error fallback is allowed.
"""
import ast
import functools
import hashlib
import importlib.metadata
import inspect
import json
import textwrap

VLLM_VERSION = '0.17.1'
UPSTREAM = 'https://github.com/vllm-project/vllm/blob/v0.17.1/vllm/model_executor/models/qwen3_next.py'
EXPECTED_CLASS_HASH = 'dcf99f0315aab6ff6d6e34fc4d32889ffda02692043a5090f5857919193b304b'


def structural_hash(source):
    # Python 3.12 adds empty type_params fields; ignore them for 3.10+ parity.
    def normalize(value):
        if isinstance(value, ast.AST):
            return {'node': type(value).__name__, **{
                key: normalize(item) for key, item in ast.iter_fields(value) if key != 'type_params'}}
        if isinstance(value, list): return [normalize(item) for item in value]
        return value
    value = normalize(ast.parse(textwrap.dedent(source)))
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def environment_versions():
    result = {}
    for name in ('vllm', 'torch', 'triton', 'flashinfer-python'):
        try: result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: result[name] = None
    if result['vllm'] != VLLM_VERSION:
        raise ValueError('GDN adapter requires exactly vLLM ' + VLLM_VERSION + '; got ' + str(result['vllm']))
    return result


def patch_class(cls, backend, observe):
    if backend not in ('original', 'fla'):
        raise ValueError('Unknown explicit GDN backend')
    if getattr(cls, '_rsi_gdn_backend', None) is not None:
        if cls._rsi_gdn_backend != backend:
            raise ValueError('Cannot change a GDN backend inside a running service')
        return
    actual = structural_hash(inspect.getsource(cls))
    if actual != EXPECTED_CLASS_HASH:
        raise ValueError('Installed GDN class differs from pinned upstream; refusing patch: ' + actual)
    parsed = ast.parse(textwrap.dedent(inspect.getsource(cls))).body[0]
    for node in parsed.body:
        if isinstance(node, ast.FunctionDef) and node.name in ('__init__', 'forward_cuda', 'forward_native'):
            if structural_hash(inspect.getsource(getattr(cls, node.name))) != structural_hash(ast.unparse(node)):
                raise ValueError('GDN method was already modified by another runtime patch')
    original_init = cls.__init__
    @functools.wraps(original_init)
    def initialize(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        if backend == 'fla': self._forward_method = self.forward_native
        target = self._forward_method
        selected = 'fla' if target.__name__ == 'forward_native' else 'flashinfer'
        if target.__name__ not in ('forward_native', 'forward_cuda'):
            raise ValueError('Unexpected GDN dispatch; refusing to run')
        observe('constructed', selected)
        first = True
        @functools.wraps(target)
        def forward(*values, **options):
            nonlocal first
            result = target(*values, **options)
            if first:
                # Written only after the selected implementation returns.
                observe('forward_succeeded', selected)
                first = False
            return result
        self._forward_method = forward
    cls.__init__ = initialize
    cls._rsi_gdn_backend = backend
    cls._rsi_gdn_source_hash = actual
