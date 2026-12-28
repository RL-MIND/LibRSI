"""Strict six-round schedule; never silently skip a rejected Data stage."""
from librsi.api import Selector


class AlternatingDataModel(Selector):
    def select(self,context,available):
        action='data' if context.iteration % 2 == 0 else 'model'
        if action not in available:
            raise ValueError('Scheduled '+action+' unavailable: inspect Data admission/qualification before continuing')
        return action
