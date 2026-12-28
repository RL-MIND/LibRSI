"""Minimal real Harness plugin; it still passes the normal formal gate."""
from librsi.api import Operator, OperatorResult


class InstructionHarness(Operator):
    kind = 'harness'

    def __init__(self, instruction):
        super().__init__()
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError('instruction must be nonempty text')
        self.instruction = instruction

    def improve(self, context, services):
        artifact = services.read_harness(context.state)
        old = artifact.get('instructions_extra', '')
        if self.instruction in old:
            return OperatorResult(reason='instruction_already_present')
        artifact['instructions_extra'] = (old + '\n' + self.instruction).strip()
        path = services.save_harness(artifact, context.workdir / 'custom-harness')
        return OperatorResult({**context.state, 'harness': str(path)},
                              {'suboperator': 'prompt_update', 'proposal': {'instruction': self.instruction}})

