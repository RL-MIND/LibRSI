"""One common outer round: operator -> paired Selection -> formal-state Audit.
There is intentionally no outer Improve evaluator or harvesting phase.
Backends expose an optimizer-only capability, not the Selection/Audit service.
"""
import copy
from .protocol import strict_pairs,digest,summarize
from .data import atomic

def run_round(*,parent,operator,optimizer_capability,evaluate,selection_rows,audit_rows,
              benchmark,iteration,directory):
    candidate=operator(copy.deepcopy(parent),optimizer_capability)
    event=dict(iteration=iteration,parent_sha256=digest(parent),candidate_sha256=None,
               accepted=False,reason='not_nominated',candidate_audit='not_evaluated')
    if candidate is not None:
        event['candidate_sha256']=digest(candidate)
        a=evaluate(parent,selection_rows,'selection-parent')
        b=evaluate(candidate,selection_rows,'selection-candidate')
        decision=strict_pairs(a,b,selection_rows)
        event.update(selection=decision,accepted=decision['accepted'],reason='accepted' if decision['accepted'] else 'selection_rejected')
    formal=copy.deepcopy(candidate if event['accepted'] else parent)
    event['formal_state_sha256']=digest(formal)
    # Persist decision before the independent observation; recovery must reuse it.
    atomic(directory/'decision.json',event)
    outcomes=evaluate(formal,audit_rows,'audit-formal')
    event['audit']=dict(state_sha256=digest(formal),report=summarize(outcomes,audit_rows,benchmark),used_for_decision=False)
    if event['accepted']:event['candidate_audit']=event['audit']
    atomic(directory/'decision.json',event)
    return formal,event
