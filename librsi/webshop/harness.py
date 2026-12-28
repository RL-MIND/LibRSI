"""Bounded WebShop prompt surfaces; artifacts cannot alter the environment."""
import copy
import json
from pathlib import Path
import sys

from .io import digest, read, write

COMMANDS = ('search', 'click')
COMPONENTS = ('instructions_extra', 'workflow_steps', 'tool_notes', 'memory.entries')


def bootstrap():
    """Expose the existing pure operator support code without starting services."""
    legacy = str(Path(__file__).resolve().parents[2] / 'decico_rsi')
    if legacy not in sys.path:
        sys.path.insert(0, legacy)


def initial():
    return {'instructions_extra': '', 'workflow_steps': [], 'tool_notes': {}, 'memory': {'entries': []}}


def validate(artifact):
    if not isinstance(artifact, dict) or set(artifact) - {'ace', 'reasoningbank'} != set(initial()):
        raise ValueError('WebShop harness requires exactly four prompt surfaces')
    if 'ace' in artifact:
        bootstrap()
        from harness.ace_context import validate_context
        validate_context(artifact['ace'])
    if 'reasoningbank' in artifact:
        bootstrap()
        from harness.reasoningbank_context import validate_context
        validate_context(artifact['reasoningbank'])
    text = artifact['instructions_extra']
    if not isinstance(text, str) or len(text) > 8000:
        raise ValueError('instructions_extra must be a string <= 8000 characters')
    steps = artifact['workflow_steps']
    if (not isinstance(steps, list) or len(steps) > 10 or
            any(not isinstance(s, str) or not s.strip() or len(s) > 600 for s in steps)):
        raise ValueError('workflow_steps must contain <= 10 nonempty strings <= 600 characters')
    notes = artifact['tool_notes']
    if (not isinstance(notes, dict) or set(notes) - set(COMMANDS) or
            any(not isinstance(s, str) or len(s) > 3000 for s in notes.values())):
        raise ValueError('tool_notes must use native WebShop search/click names and strings <= 3000 characters')
    memory = artifact['memory']
    if not isinstance(memory, dict) or set(memory) != {'entries'}:
        raise ValueError('memory requires entries only')
    entries = memory['entries']
    if (not isinstance(entries, list) or len(entries) > 8 or
            any(not isinstance(s, str) or not s.strip() or len(s) > 500 for s in entries)):
        raise ValueError('memory.entries must contain <= 8 nonempty strings <= 500 characters')
    return artifact


def render(policy, artifact=None):
    if artifact is None:
        return policy
    validate(artifact)
    parts = []
    if artifact.get('ace'):
        bootstrap()
        from harness.ace_context import render_context
        parts.append(render_context(artifact['ace']))
    if artifact['instructions_extra']:
        parts.append('Supplementary guidance:\n' + artifact['instructions_extra'])
    if artifact['workflow_steps']:
        parts.append('Advisory workflow:\n' + '\n'.join(artifact['workflow_steps']))
    if artifact['tool_notes']:
        parts.append('Command usage notes:\n' + '\n'.join(
            f'{name}: {value}' for name, value in sorted(artifact['tool_notes'].items())))
    if artifact['memory']['entries']:
        parts.append('Reusable lessons:\n' + '\n'.join(artifact['memory']['entries']))
    # Query-conditioned ReasoningBank retrieval is performed after reset by the
    # evaluator, using the initial visible observation and the frozen artifact.
    if not parts:
        return policy
    return policy + '\n\n' + '\n\n'.join(parts) + (
        '\n\nThe environment command protocol above remains authoritative. '
        'Return exactly one plain-text search[query] or click[target] command; '
        'do not emit reasoning or tool calls.')


def save(artifact, directory):
    validate(artifact)
    path = Path(directory) / digest(artifact)
    target = path / 'artifact.json'
    if target.exists() and read(target) != artifact:
        raise ValueError('Harness artifact identity changed')
    write(target, artifact)
    return str(path.resolve())


class PromptComponents:
    """GEPA serialization for effective WebShop prompt components."""

    def __init__(self, artifact, components, rows):
        validate(artifact)
        if not components or len(set(components)) != len(components) or set(components) - set(COMPONENTS):
            raise ValueError('Unknown or duplicate WebShop prompt components')
        if any(r.get('domain') != 'webshop' or r.get('split_role') != 'improve' for r in rows):
            raise ValueError('WebShop prompt search only accepts Improve rows')
        self.artifact = copy.deepcopy(artifact)
        self.components = tuple(components)
        self.known_tools = list(COMMANDS)
        self.seed = {name: (artifact[name] if name == 'instructions_extra' else json.dumps(
            artifact['memory']['entries'] if name == 'memory.entries' else artifact[name],
            ensure_ascii=False, sort_keys=True)) for name in components}

    def artifact_for(self, candidate):
        if not isinstance(candidate, dict) or set(candidate) != set(self.components):
            raise ValueError('Candidate must contain exactly the selected components')
        artifact = copy.deepcopy(self.artifact)
        for name, value in candidate.items():
            if not isinstance(value, str):
                raise ValueError('GEPA component must be a string')
            value = value if name == 'instructions_extra' else json.loads(value)
            if name == 'memory.entries':
                artifact['memory']['entries'] = value
            else:
                artifact[name] = value
        return validate(artifact)

    def reflection_templates(self):
        from gepa.strategies.instruction_proposal import InstructionProposalSignature
        from librsi.operators.gepa_components import CONTRACTS
        return {name: InstructionProposalSignature.default_prompt_template +
                '\n\nWebShop component contract: ' + name + ': ' + CONTRACTS[name] +
                '\nThese are prompt segments for ONE shopping text agent. Tool names mean native '
                'search and click commands, not JSON function calls. Keep the immutable '
                'search[query]/click[target] protocol. Learn reusable guidance; never memorize '
                'task IDs, product IDs, requested products or task-specific answers. '
                'Return the complete replacement in the requested code block.'
                for name in self.components}
