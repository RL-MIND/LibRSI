"""Schedule complete-agent proposals. All callbacks run in the caller's process."""
from copy import deepcopy
from pathlib import Path
from time import monotonic

from .data import atomic
from .plan import BUDGET
from .protocol import METHODS, digest, strict_pairs, summarize
from .release import require, splits

ALLOWED = {'data': {'checkpoint','pool'}, 'hp': {'checkpoint','recipe'},
           'harness': {'harness'}}

def execute(*, initial, schedule, operators, rows, evaluate, benchmark, output, seed):
    """Use JSON states with immutable content IDs. Audit is a write-only observer.

    A callback receives private copies of agent, Improvement, private memory,
    plus the invocation spec. It returns (candidate or None, memory, usage).
    Concrete backends enforce budgets at execution. This layer checks receipts.
    """
    splits(rows)
    require({'checkpoint','pool','harness'} <= initial.keys(), 'Incomplete agent')
    schedule = list(schedule)
    require(schedule and all(op in METHODS and op in operators for op in schedule),
            'Unknown or unbound operator')
    directory = Path(output)
    directory.mkdir(exist_ok=False, parents=True)
    state = deepcopy(initial)
    memory = {}
    atomic(directory/'run.json', dict(benchmark=benchmark, seed=seed, initial=initial,
           schedule=schedule, budgets=BUDGET, splits={k:digest(v) for k,v in rows.items()}))

    def score(agent, role, stage, folder):
        tasks = rows[role]
        results = evaluate(deepcopy(agent), deepcopy(tasks), stage)
        strict_pairs(results,results,tasks)
        atomic(folder/(stage+'.json'), dict(state=digest(agent), outcomes=results,
               summary=summarize(results,tasks,benchmark)))
        return results

    score(state,'audit','test',directory/'round-0')
    for t, method in enumerate(schedule,1):
        start = monotonic()
        folder = directory/f'round-{t}'
        kind = METHODS[method]
        spec = dict(round=t, seed=seed, method=method, limit=BUDGET[kind])
        candidate, private, usage = operators[method](
            deepcopy(state),deepcopy(rows['improve']),deepcopy(memory.get(method)),spec.copy())
        memory[method] = deepcopy(private)
        units = usage['units']
        require(type(units) is int and 0 <= units <= spec['limit'], 'Budget exceeded')
        record = dict(**spec, parent=digest(state), nominated=candidate is not None,
                      accepted=False, selection=None, candidate=None, usage=usage)
        if candidate is not None:
            require(state.keys() <= candidate.keys(), 'Partial proposal')
            changed = {k for k in candidate if k not in state or state[k]!=candidate[k]}
            require(changed <= ALLOWED[kind], 'Proposal crosses a dimension boundary')
            if kind=='data':
                require(units==128 and changed==ALLOWED[kind], 'Unsealed data or checkpoint')
            if kind=='hp':
                require(units>0 and 'checkpoint' in changed, 'No trained candidate')
            record['candidate'] = digest(candidate)
            parent = score(state,'selection','validation-parent',folder)
            trial = score(candidate,'selection','validation-candidate',folder)
            pair = strict_pairs(parent,trial,rows['selection'])
            record.update(selection=pair,accepted=pair['accepted'])
            if pair['accepted']:
                state = deepcopy(candidate)
        record['retained'] = digest(state)
        atomic(folder/'decision.json',record)
        atomic(folder/'state.json',state)
        atomic(folder/'private.json',memory)
        score(state,'audit','test',folder)
        atomic(folder/'elapsed.json',{'seconds':monotonic()-start})
    return state
