"""Persist development/transfer roles across operator sessions in a campaign."""
from collections import defaultdict
from pathlib import Path
from common import digest, read_json, write_json


def allocate(rows, diagnosis, cfg, transfer, run_root, session_id):
    from controller.operator_session import group_key, SessionStopped
    path = Path(run_root)/'panel-roles.json'
    doc = read_json(path) if path.exists() else {'sessions':{},'roles':{}}
    signature = digest([rows,diagnosis,cfg,transfer])
    key = digest(session_id)
    if key in doc['sessions']:
        saved = doc['sessions'][key]
        if saved['signature']!=signature: raise ValueError('Frozen panel inputs changed')
        return tuple(saved['panels'])
    evidence = {(e['domain'],str(e['task_id'])):e for e in diagnosis.get('evidence',[])}
    def failed(row):
        e=evidence.get((row['domain'],str(row['task_id'])),{})
        return bool(e.get('failure_labels') or e.get('benchmark_resolved') is False)
    def balanced(items,count):
        buckets=defaultdict(list)
        for r in items:
            e=evidence.get((r['domain'],str(r['task_id'])),{})
            typ=tuple(sorted(e.get('failure_labels') or ['control']))
            tools=tuple(t.get('function',{}).get('name','') for t in r.get('tools',[]))
            buckets[(r['domain'],typ,tools)].append(r)
        for bucket in buckets.values(): bucket.sort(key=lambda r:digest(group_key(r)))
        result=[]
        while buckets and len(result)<count:
            for k in sorted(list(buckets)):
                result.append(buckets[k].pop(0))
                if not buckets[k]:del buckets[k]
                if len(result)==count:break
        return result
    unique={}
    for r in rows:
        if r.get('split_role')!='improve': raise ValueError('Only improve panels allowed')
        group=group_key(r)
        if doc['roles'].get(group)=='transfer':continue
        if group not in unique or failed(r):unique[group]=r
    available=list(unique.values())
    fresh=[r for r in available if group_key(r) not in doc['roles']]
    rt=balanced([r for r in fresh if failed(r)],min(transfer['transfer_target_tasks'],
            max(0,sum(failed(r) for r in available)-1)))
    rc=balanced([r for r in fresh if not failed(r)],transfer['transfer_control_tasks'])
    reserved={group_key(r) for r in rt+rc}
    development=[r for r in available if group_key(r) not in reserved]
    targets=balanced([r for r in development if failed(r)],cfg['target_tasks'])
    controls=balanced([r for r in development if not failed(r)],cfg['control_tasks'])
    if not targets or not rt or len(controls)!=cfg['control_tasks'] or len(rc)!=transfer['transfer_control_tasks']:
        raise SessionStopped('insufficient_evidence',{'reason':'not enough disjoint development and never-exposed transfer groups'})
    for r in targets+controls:doc['roles'][group_key(r)]='development'
    for r in rt+rc:doc['roles'][group_key(r)]='transfer'
    panels=[targets,controls,rt,rc]
    doc['sessions'][key]={'signature':signature,'panels':panels}
    write_json(path,doc)
    return tuple(panels)
