"""ALFWorld-only prompt artifact. No executable code or environment changes."""
import copy
import json

from .io import digest, read, write

COMMANDS = ('look', 'inventory', 'go to', 'open', 'close', 'take', 'move',
            'clean', 'heat', 'cool', 'use')
COMPONENTS = ('instructions_extra', 'workflow_steps', 'tool_notes', 'memory.entries')


def initial():
    return {'instructions_extra': '', 'workflow_steps': [], 'tool_notes': {}, 'memory': {'entries': []}}


def validate(artifact):
    if isinstance(artifact, dict) and 'ace' in artifact:
        from .campaign import bootstrap
        bootstrap()
        from harness.ace_context import validate_context
        validate_context(artifact['ace'])
    if isinstance(artifact,dict) and 'reasoningbank' in artifact:
        from .campaign import bootstrap
        bootstrap()
        from harness.reasoningbank_context import validate_context
        validate_context(artifact['reasoningbank'])
    if not isinstance(artifact, dict) or set(artifact)-{'reasoningbank', 'ace'} != set(initial()):
        raise ValueError('ALFWorld harness requires exactly four prompt surfaces')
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
        raise ValueError('tool_notes must use native ALFWorld command names and strings <= 3000 characters')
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
    if not parts:
        return policy  # Byte-identical baseline and empty-harness prompts.
    return policy + '\n\n' + '\n\n'.join(parts) + (
        '\n\nThe environment command protocol above remains authoritative. '
        'Return exactly one plain-text command; do not emit reasoning or tool calls.')


def save(artifact, directory):
    from pathlib import Path
    validate(artifact)
    path = Path(directory) / digest(artifact)
    target = path / 'artifact.json'
    if target.exists() and read(target) != artifact:
        raise ValueError('Harness artifact identity changed')
    write(target, artifact)
    return str(path.resolve())


class PromptComponents:
    """The same GEPA serialization contract, applied to actual ALFWorld prompts."""
    def __init__(self, artifact, components, rows):
        validate(artifact)
        if not components or len(set(components)) != len(components) or set(components) - set(COMPONENTS):
            raise ValueError('Unknown or duplicate ALFWorld prompt components')
        if any(r.get('domain') != 'alfworld' or r.get('split_role') != 'improve' for r in rows):
            raise ValueError('ALFWorld prompt search only accepts Improve rows')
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
                '\n\nALFWorld component contract: ' + name + ': ' + CONTRACTS[name] +
                '\nThese are prompt segments for ONE text-environment agent. Tool names mean native '
                'command names, not JSON function calls. Keep the immutable one-command protocol. '
                'Learn reusable guidance; never memorize game IDs or task-specific answers. '
                'Return the complete replacement in the requested code block.'
                for name in self.components}
