"""Encode BFCL's executable prompt surfaces as GEPA text components."""
import copy
import json


COMPONENTS = ('instructions_extra', 'workflow_steps', 'tool_notes', 'memory.entries')
CONTRACTS = {
    'instructions_extra': 'Plain supplementary instructions, at most 8000 characters.',
    'workflow_steps': 'A JSON array of at most 10 nonempty strings, each at most 600 characters. '
                      'These are advisory planning steps, not an executable workflow.',
    'tool_notes': 'A JSON object mapping tool names to usage notes, each at most 3000 characters. '
                  'Use only tool names from the supplied known_tool_names. Do not edit tool schemas.',
    'memory.entries': 'A JSON array of at most 8 strings, each at most 500 characters, containing '
                      'generalizable lessons rather than memorized task answers.',
}


class PromptComponents:
    def __init__(self, artifact, components, rows):
        from harness.manager import for_domain, validate_artifact
        validate_artifact(artifact)
        self.artifact = copy.deepcopy(artifact)
        self.layer = for_domain(artifact, 'bfcl')
        self.components = tuple(components)
        self.scoped = 'bfcl' in artifact.get('domain_overrides', {})
        self.known_tools = sorted({tool['function']['name'] for row in rows for tool in row.get('tools', [])}
                                  | set(self.layer['tool_notes']))
        # BFCL renders advisory fields only when scoped and different from root.
        # Encode the behavior actually in use, not dormant root-level strings.
        effective = copy.deepcopy(self.layer)
        for field, empty in (('workflow_steps', []), ('tool_notes', {}), ('memory', {'entries': []})):
            if not self.scoped or effective[field] == artifact[field]:
                effective[field] = copy.deepcopy(empty)
        self.seed = {name: self.encode(name, self.value(effective, name)) for name in self.components}

    @staticmethod
    def value(layer, name):
        return layer['memory']['entries'] if name == 'memory.entries' else layer[name]

    @staticmethod
    def encode(name, value):
        return value if name == 'instructions_extra' else json.dumps(value, ensure_ascii=False, sort_keys=True)

    def artifact_for(self, candidate):
        from harness.manager import validate_artifact
        if not isinstance(candidate, dict) or set(candidate) != set(self.components):
            raise ValueError('GEPA candidate must contain exactly the configured components')
        values = {}
        for name, text in candidate.items():
            if not isinstance(text, str):
                raise ValueError('GEPA components must be strings')
            values[name] = text if name == 'instructions_extra' else json.loads(text)
            if name in ('workflow_steps', 'memory.entries') and not isinstance(values[name], list):
                raise ValueError(name + ' must decode to a JSON array')
            if name == 'tool_notes':
                if not isinstance(values[name], dict) or set(values[name]) - set(self.known_tools):
                    raise ValueError('tool_notes must be a JSON object using known tool names')
        # JSON whitespace/key order alone must not create a different Harness.
        if all(values[name] == (self.seed[name] if name == 'instructions_extra'
                               else json.loads(self.seed[name])) for name in self.components):
            return copy.deepcopy(self.artifact)
        artifact, layer = copy.deepcopy(self.artifact), copy.deepcopy(self.layer)
        for name, value in values.items():
            if name == 'memory.entries':
                layer['memory']['entries'] = value
            else:
                layer[name] = value
        # Keep the original single-prompt route for the prompt-only ablation.
        if self.components == ('instructions_extra',) and not self.scoped:
            artifact['instructions_extra'] = values['instructions_extra']
        else:
            # Neutralize root anchors ONLY for selected advisory components. This
            # lets an explicitly selected value equal to an old root value render
            # correctly, and avoids activating dormant unselected root guidance.
            for name, empty in (('workflow_steps', []), ('tool_notes', {}), ('memory.entries', [])):
                if name in values:
                    if name == 'memory.entries':
                        artifact['memory']['entries'] = empty
                    else:
                        artifact[name] = empty
            artifact.setdefault('domain_overrides', {})['bfcl'] = layer
        validate_artifact(artifact)
        return artifact

    def reflection_templates(self):
        from gepa.strategies.instruction_proposal import InstructionProposalSignature
        # Keep the official reflection prompt, adding only the serialization and
        # runtime contract needed to apply its output to this host system.
        original = InstructionProposalSignature.default_prompt_template
        return {name: original + '\n\nHost-system component contract:\n'
                + name + ': ' + CONTRACTS[name]
                + '\nReturn the complete replacement for this component within the requested code block. '
                  'The immutable task policy and tool schemas remain authoritative. '
                  'Preserve the other components; learn reusable guidance from the examples.'
                for name in self.components}
