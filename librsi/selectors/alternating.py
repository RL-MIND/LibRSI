"""Alternate actual Data/Model dispatches, preparing data until Model is eligible."""
from librsi.api import Selector


class AlternatingDataModel(Selector):
    def select(self, context, available):
        last = next((r['operator'] for r in reversed(context.history)
                     if r.get('operator') in ('data', 'model')), None)
        expected = 'model' if last == 'data' else 'data'
        if expected == 'model' and expected not in available and 'data' in available:
            return 'data'
        if expected not in available:
            raise ValueError('Alternation requires ' + expected + '; its prerequisites are unmet')
        return expected
