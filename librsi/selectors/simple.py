import random
from librsi.api import Selector


class RandomSelector(Selector):
    def select(self, context, available):
        return random.Random(context.seed).choice(available)


class FixedOrderSelector(Selector):
    def __init__(self, order=None, strict=False):
        super().__init__()
        if type(strict) is not bool:
            raise ValueError('strict must be a boolean')
        self.strict = strict
        self.order = order or ['data', 'harness', 'model']
        if (set(self.order) != {'data', 'harness', 'model'} or len(self.order) != 3):
            raise ValueError('order must be a permutation of the three operator kinds')

    def planned_operator(self, context):
        return self.order[context.iteration % len(self.order)] if self.strict else None

    def select(self, context, available):
        if self.strict:
            action = self.planned_operator(context)
            if action not in available:
                raise ValueError('Scheduled operator is not configured: ' + action)
            return action
        start = self._state.get('next', 0)
        for offset in range(len(self.order)):
            index = (start + offset) % len(self.order)
            if self.order[index] in available:
                self._state['next'] = (index + 1) % len(self.order)
                return self.order[index]
        raise ValueError('No available operator')


class HarnessOnlySelector(Selector):
    """Single-operator reproduction; never chooses Data or Model."""
    def select(self, context, available):
        if 'harness' not in available:
            raise ValueError('Harness-only reproduction requires an available Harness')
        return 'harness'

class ModelOnlySelector(Selector):
    def select(self, context, available):
        if 'model' not in available:
            raise ValueError('Model-only reproduction requires an available Model operator')
        return 'model'
