"""Harness artifact: the tunable layer around the frozen domain policy/tools.

Pure-Python replacement for RSI-SWE's TS genome bridge. Same ideas: whitelisted
surfaces, hard validation, no-op rejection, content-addressed versions.

Surfaces (all optional, defaults produce the baseline harness):
  instructions_extra : str   <= 8000 chars, appended guidance layer
  workflow_steps     : list  1..10 steps, each <= 600 chars
  tool_notes         : dict  per-tool usage notes (<= 3000 chars each)
  context            : {'tool_output_chars': int in [1000, 20000],
                        optional 'compact_tool_json': bool}
  verification       : {'before_done': bool}
  memory             : {'entries': list of <= 8 generic lessons (<= 500 chars)}
"""
import copy
from pathlib import Path

from common import digest, read_json, write_json

FORBIDDEN_TOKENS = ('###STOP###', 'evaluation_criteria', 'reward_basis')

DEFAULT_ARTIFACT = {'instructions_extra': '', 'workflow_steps': [], 'tool_notes': {},
                    'context': {'tool_output_chars': 6000},
                    'verification': {'before_done': False},
                    'memory': {'entries': []}}

_SURFACES = set(DEFAULT_ARTIFACT)


def validate_artifact(artifact, known_tool_names=None):
    if not isinstance(artifact, dict) or not _SURFACES <= set(artifact) <= _SURFACES | {'domain_overrides', 'ace', 'reasoningbank'}:
        raise ValueError(f'artifact surfaces must be exactly {_SURFACES}')
    if 'reasoningbank' in artifact:
        from harness.reasoningbank_context import validate_context
        validate_context(artifact['reasoningbank'])
    if 'ace' in artifact:
        from harness.ace_context import validate_context
        validate_context(artifact['ace'])
    overrides = artifact.get('domain_overrides', {})
    if not isinstance(overrides, dict):
        raise ValueError('domain_overrides must map domains to complete harness layers')
    for domain, layer in overrides.items():
        if domain != 'bfcl' or not isinstance(layer, dict) or set(layer) != _SURFACES:
            raise ValueError('Invalid domain override or nested override')
        validate_artifact(layer, known_tool_names)
    extra = artifact['instructions_extra']
    if not isinstance(extra, str) or len(extra) > 8000:
        raise ValueError('instructions_extra must be a string <= 8000 chars')
    steps = artifact['workflow_steps']
    if not isinstance(steps, list) or len(steps) > 10 \
            or any(not isinstance(s, str) or not s.strip() or len(s) > 600 for s in steps):
        raise ValueError('workflow_steps must be 0..10 non-empty strings <= 600 chars')
    notes = artifact['tool_notes']
    if not isinstance(notes, dict) \
            or any(not isinstance(k, str) or not isinstance(v, str) or len(v) > 3000
                   for k, v in notes.items()):
        raise ValueError('tool_notes must map tool names to <= 3000 char strings')
    if known_tool_names is not None:
        unknown = set(notes) - set(known_tool_names)
        if unknown:
            raise ValueError(f'tool_notes reference unknown tools: {unknown}')
    context = artifact['context']
    if not isinstance(context, dict) \
            or not {'tool_output_chars'} <= set(context) <= {'tool_output_chars', 'compact_tool_json', 'adaptive_tool_output'} \
            or not isinstance(context['tool_output_chars'], int) \
            or not 1000 <= context['tool_output_chars'] <= 20000:
        raise ValueError('context.tool_output_chars must be an int in [1000, 20000]')
    if 'compact_tool_json' in context and type(context['compact_tool_json']) is not bool:
        raise ValueError('context.compact_tool_json must be a bool')
    if 'adaptive_tool_output' in context and type(context['adaptive_tool_output']) is not bool:
        raise ValueError('adaptive_tool_output must be boolean')
    verification = artifact['verification']
    from harness.runtime_checks import validate_settings
    validate_settings(verification)
    if known_tool_names is not None and any(
            name not in known_tool_names for rule in verification.get('tool_dependencies',[]) for name in rule.values()):
        raise ValueError('Workflow prerequisite references an unknown tool')
    entries = artifact['memory']['entries']
    if set(artifact['memory']) != {'entries'} or not isinstance(entries, list) \
            or len(entries) > 8 \
            or any(not isinstance(e, str) or len(e) > 500 for e in entries):
        raise ValueError('memory.entries must be <= 8 strings of <= 500 chars')
    blob = extra + ''.join(steps) + ''.join(notes.values()) + ''.join(entries)
    lowered = blob.lower()
    for token in FORBIDDEN_TOKENS:
        if token.lower() in lowered:
            raise ValueError(f'artifact may not contain {token!r}')
    return artifact


def without_bookkeeping(artifact):
    value = copy.deepcopy(artifact)
    if value['context'].get('compact_tool_json') is False:
        value['context'].pop('compact_tool_json')
    if not value['instructions_extra']:
        value['instructions_extra'] = ''
    overrides = value.pop('domain_overrides', {})
    normalized = {d: without_bookkeeping(layer) for d, layer in overrides.items()}
    normalized = {d: layer for d, layer in normalized.items() if layer != value}
    if normalized:
        value['domain_overrides'] = normalized
    return value


def save_version(directory, artifact, parent=None, proposal=None, known_tool_names=None):
    validate_artifact(artifact, known_tool_names)
    if parent is not None:
        previous = read_json(Path(parent) / 'artifact.json')
        validate_artifact(previous)
        if without_bookkeeping(artifact) == without_bookkeeping(previous):
            raise ValueError('harness proposal does not change the artifact')
    identity = digest(artifact)
    directory = Path(directory) / identity[:16]
    # exist_ok + content re-verify: alluxio ghost entries can flip exists()
    # to False while mkdir still hits EEXIST (observed with a lingering
    # half-dead process racing a fresh run).
    directory.mkdir(parents=True, exist_ok=True)
    existing = directory / 'artifact.json'
    if existing.exists():
        if read_json(existing) == artifact:
            return directory
        raise ValueError('harness hash collision')
    write_json(existing, artifact)
    write_json(directory / 'provenance.json',
               {'sha256': identity, 'parent': parent, 'proposal': proposal,
                'backend': 'harness.manager (pure python)'})
    return directory


def initial_artifact():
    return copy.deepcopy(DEFAULT_ARTIFACT)


def for_domain(artifact, domain):
    """Resolve a complete domain layer; legacy root fields remain the fallback.

    A scoped artifact requires an explicit domain: silently ignoring it would
    turn a proposed update into a no-op during execution.
    """
    validate_artifact(artifact)
    overrides = artifact.get('domain_overrides', {})
    if overrides and domain is None:
        raise ValueError('Domain is required for a scoped harness')
    return copy.deepcopy(overrides.get(domain, {k: artifact[k] for k in _SURFACES}))
