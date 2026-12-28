"""Opt-in cumulative generation budgets, scoped to one executing episode."""
from contextlib import contextmanager
from contextvars import ContextVar
import math
import time

_active = ContextVar('episode_generation_budget', default=None)
DEFAULTS = {'seconds': 1200, 'output_chars': 65536}


class BudgetExceeded(Exception):
    def __init__(self, kind, budget):
        self.kind = kind
        self.signal = {**budget, 'elapsed_seconds': time.monotonic() - budget['started']}
        super().__init__(kind)


@contextmanager
def episode_budget(settings=None):
    limits = {**DEFAULTS, **(settings or {})}
    if set(limits) != set(DEFAULTS): raise ValueError('Unknown episode budget setting')
    if type(limits['seconds']) not in (int, float) or not math.isfinite(limits['seconds']) or limits['seconds'] <= 0:
        raise ValueError('Budget seconds must be positive and finite')
    if type(limits['output_chars']) is not int or limits['output_chars'] <= 0:
        raise ValueError('Budget output_chars must be a positive integer')
    budget = {**limits, 'started': time.monotonic(), 'generated_chars': 0}
    token = _active.set(budget)
    try: yield budget
    finally: _active.reset(token)


def remaining():
    budget = _active.get()
    if budget is None: return None
    value = budget['seconds'] - (time.monotonic() - budget['started'])
    if value <= 0: raise BudgetExceeded('episode_time_budget', budget)
    return value


def observe(delta):
    budget = _active.get()
    if budget is None: return
    budget['generated_chars'] += sum(len(delta.get(k) or '') for k in ('content', 'reasoning', 'reasoning_content'))
    budget['generated_chars'] += sum(len((t.get('function') or {}).get(k) or '')
        for t in delta.get('tool_calls') or [] for k in ('name', 'arguments'))
    remaining()
    if budget['generated_chars'] > budget['output_chars']:
        raise BudgetExceeded('episode_output_budget', budget)
