"""Explicit, hash-verified task migration from an immutable parent campaign."""
import copy
from pathlib import Path
from common import read_json,write_json,file_sha256,digest
from controller.evaluation_tasks import TaskRecords
from controller.state_assets import fingerprint
from infra import InspectionRequired

def migrate(root, rows, state, config, identity):
    parent=config.get('_recovery_parent')
    if not parent:return
    root=Path(root);parent=Path(parent)
    from project_paths import PROJECT_ROOT
    if not parent.resolve().is_relative_to(PROJECT_ROOT):
        raise InspectionRequired('Recovery parent escapes this project')
    # Actual receiver roots always live under this campaign run directory.
    run=next((p for p in root.parents if p.name=='run'),None)
    if run is None:return
    relative=root.relative_to(run)
    # Import only the initial baseline, never candidate/gate measurements.
    if relative.parts[0]=='selection' and (run/'baseline.json').exists():return
    if relative.parts[0]=='selection':
        candidates=list((parent/'run/selection').glob('*/evaluation-tasks.json'))
        if len(candidates)!=1:raise InspectionRequired('Ambiguous parent selection')
        source=candidates[0].parent
    elif (relative.parts[0]=='baseline-audit' and len(relative.parts)==3 and relative.parts[2]=='evaluation') or str(relative)=='iterations/000/improve':
        source=parent/'run'/relative
    else:return
    if not (source/'evaluation-tasks.json').exists():return
    receipt=root/'recovery-import.json'
    if receipt.exists():return
    original=read_json(parent/'config.json')
    # Only the deployment location and this explicit migration declaration differ.
    receiver={k:v for k,v in config.items() if not k.startswith('_')}
    expected={k:v for k,v in original.items() if not k.startswith('_')}
    permitted={'data','student_service_ownership','serving_backend'}
    changed={k for k in set(receiver)|set(expected) if receiver.get(k)!=expected.get(k)}
    if changed-permitted:raise InspectionRequired('Recovery changed evaluation settings: '+str(changed-permitted))
    for field in ['student','serving_requirements']:
        if receiver[field]!=expected[field]:raise InspectionRequired('Model/capacity changed')
    old_state=read_json(parent/'run/baseline.json')['state']
    if fingerprint(old_state)!=fingerprint(state):raise InspectionRequired('Recovery changed evaluated assets')
    source_id=read_json(source/'evaluation-request.json')['request_sha256']
    old=TaskRecords(source,source_id,rows,old_state,config)
    dest=TaskRecords(root,identity,rows,state,config)
    attempt=root/'evaluation-attempts/recovery-import';attempt.mkdir(parents=True,exist_ok=True)
    entries=[]
    def register(row,result,source_path):
        before=copy.deepcopy(result);old_dir=Path(result['episode_dir']);new_dir=attempt/old_dir.name
        new_dir.mkdir(exist_ok=True)
        import shutil
        for item in old_dir.iterdir():
            target=new_dir/item.name
            if item.is_symlink():raise InspectionRequired('Recovery evidence symlink')
            if item.is_dir():shutil.copytree(item,target,dirs_exist_ok=True)
            else:shutil.copy2(item,target)
        result=copy.deepcopy(result);result['episode_dir']=str(new_dir.resolve())
        write_json(new_dir/'outcome.json',result)
        dest.commit(row,result,persist=False)
        entries.append({'task_id':row['task_id'],'source_outcome':str(source_path),'source_sha256':file_sha256(source_path),
            'destination_outcome':str(new_dir/'outcome.json'),'score_unchanged':result['resolved']==before['resolved'],
            'seed_unchanged':result['seed']==before['seed']})
    for row in rows:
        result=old.get(row)
        if result is not None and dest.get(row) is None:
            register(row,result,Path(result['episode_dir'])/'outcome.json')
    # The prior failed SPIN audit has a separately sealed, no-resampling repair.
    supplemental=config.get('_recovery_audit_supplement')
    if supplemental and str(relative)=='baseline-audit/iteration-audit-1/evaluation' and len(dest.results)<len(rows):
        extra=Path(supplemental);doc=read_json(extra/'result.json');seal=read_json(extra/'sealed-repair.json')
        if seal['parent']!=str(parent.parent) or doc['status']!='complete' or doc['model_calls']!=0:
            raise InspectionRequired('Invalid supplemental audit provenance')
        if file_sha256(parent/'run/baseline-audit/iteration-audit-1/result.json')!=seal['source_failure_sha256']:
            raise InspectionRequired('Original audit failure changed')
        for row in rows:
            if dest.get(row) is None:
                matches=list((extra/'run/evaluation').glob('*/outcome.json'))
                matches=[p for p in matches if read_json(p)['task_id']==row['task_id']]
                if len(matches)!=1:raise InspectionRequired('Missing unique replayed outcome')
                register(row,read_json(matches[0]),matches[0])
    write_json(dest.path,dest.doc)
    write_json(receipt,{'schema_version':1,'source':str(source),'source_identity':source_id,'destination_identity':identity,
        'entries':entries,'migrated_tasks':len(entries),'model_calls':0,'complete_task_scores_never_resampled':True})
