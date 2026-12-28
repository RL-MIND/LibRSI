"""Explicit resource-amendment migration of every committed baseline task."""
from copy import deepcopy
from pathlib import Path
import shutil
from common import digest,file_sha256,read_json,write_json
from controller.state_assets import fingerprint
from controller.frozen_campaign import verify
from infra import InspectionRequired

ALLOWED={'controller/decision_router.py','controller/evaluation_records.py',
 'controller/sealed_evaluation_recovery.py','controller/gpu_pool_recovery.py',
 'evaluation/runner.py','modeling/client.py','modeling/elastic_gpu_pool.py'}
KEYS=['selection']+['baseline-audit/iteration-audit-'+str(i)+'/evaluation' for i in range(3)]+['iterations/000/improve']


def normalized(config):
 value=deepcopy(config)
 for k in ('data','workers','completed_task_recovery','sealed_evaluation_recovery','gpu_pool_recovery','elastic_gpu_pool'):value.pop(k,None)
 if value.get('serving_backend',{}).get('receipt_dirs'):
  value['serving_backend']['receipt_dirs']={r:'<verified-worker>' for r in value['serving_backend']['receipt_dirs']}
 return value


def build_manifest(source,destination):
 source=Path(source).resolve();cfg=verify(source);run=source/'run';state=read_json(run/'baseline.json')['state']
 if state.get('recipe') or state.get('adapter_path') or state.get('data_path'):raise ValueError('Resource amendment requires unoptimized baseline')
 f=run/'controller-state.json'
 if f.exists() and (read_json(f).get('history') or read_json(f).get('training_pool')):raise ValueError('Cannot reset committed learning')
 entries={}
 for key in KEYS:
  roots=list((run/'selection').glob('*')) if key=='selection' else [run/key]
  for root in roots:
   cache=root/'evaluation-tasks.json';binding=root/'evaluation-request.json'
   if not cache.exists():continue
   doc=read_json(cache)
   if not binding.exists() or doc['request_sha256']!=read_json(binding)['request_sha256']:raise InspectionRequired('Source task cache identity mismatch')
   entries[key]={'source':str(root),'cache_sha256':file_sha256(cache),'request_sha256':doc['request_sha256'],'count':len(doc['tasks'])}
 if 'selection' not in entries:raise ValueError('Completed Selection is required')
 write_json(destination,{'version':1,'source':str(source),'config_sha256':file_sha256(source/'config.json'),'frozen_plan_sha256':file_sha256(source/'frozen-plan.json'),'source_manifest_sha256':file_sha256(source/'source-manifest.json'),'partition_sha256':file_sha256(Path(cfg['data'])/'manifest.json'),'state':state,'assets':fingerprint(state),'entries':entries,'resource_change':{'old_workers':cfg['workers'],'new_workers':3,'one_inflight_per_gpu':True},'all_committed_positive_and_negative_tasks':True})
 return {'version':1,'manifest':str(Path(destination).absolute()),'sha256':file_sha256(destination)}


def inherit(records,rows,state,config):
 spec=config.get('gpu_pool_recovery')
 if not spec:return
 root=records.root;run=None;key=None
 if root.parent.name=='selection' and root.parent.parent.name=='run':key='selection';run=root.parents[1]
 else:
  for value in KEYS[1:]:
   parts=Path(value).parts
   if root.parts[-len(parts):]==parts:key=value;run=root.parents[len(parts)-1];break
 if key is None:return
 if spec.get('version')!=1 or file_sha256(spec['manifest'])!=spec['sha256']:raise InspectionRequired('GPU migration manifest changed')
 doc=read_json(spec['manifest']);source=Path(doc['source']);entry=doc['entries'].get(key)
 if entry is None:return
 a,b=deepcopy(state),deepcopy(doc['state']);a.pop('harness',None);b.pop('harness',None)
 if a!=b or fingerprint(state)!=doc['assets']:return
 old=verify(source)
 if config.get('workers')!=3 or old.get('workers')!=1 or normalized(config)!={**normalized(old),**{k:v for k,v in config.items() if k in ('_temperature','_attempt')}}:
  raise InspectionRequired('Resource amendment changed method settings')
 for name,field in [('config.json','config_sha256'),('frozen-plan.json','frozen_plan_sha256'),('source-manifest.json','source_manifest_sha256')]:
  if file_sha256(source/name)!=doc[field]:raise InspectionRequired('Source frozen inputs changed')
 if file_sha256(Path(config['data'])/'manifest.json')!=doc['partition_sha256']:raise InspectionRequired('GPU migration partition changed')
 original_cfg={**deepcopy(old),**{k:v for k,v in config.items() if k in ('_temperature','_attempt')}}
 original_id=digest({'rows':rows,'state':doc['state'],'assets':doc['assets'],'config':original_cfg})
 if original_id!=entry['request_sha256']:raise InspectionRequired('GPU migration original request differs')
 x=read_json(source/'source-manifest.json')['sha256'];y=read_json(run.parent/'source-manifest.json')['sha256'];changed={k for k in x.keys()|y.keys() if x.get(k)!=y.get(k)}
 if not changed or changed-ALLOWED:raise InspectionRequired('GPU migration runtime changes exceed declared resource repair')
 source_root=Path(entry['source']);cache=source_root/'evaluation-tasks.json'
 if file_sha256(cache)!=entry['cache_sha256']:raise InspectionRequired('Source task cache changed')
 saved=read_json(cache)
 if len(saved['tasks'])!=entry['count']:raise InspectionRequired('Source committed task count changed')
 rowmap={records.key(r):r for r in rows}
 for task,meta in sorted(saved['tasks'].items()):
  if task not in rowmap or meta['row_sha256']!=digest(rowmap[task]):raise InspectionRequired('Source task row changed')
  for relative,sha in meta['evidence_sha256'].items():
   p=(source_root/relative).resolve()
   if not p.is_relative_to(source_root.resolve()) or file_sha256(p)!=sha:raise InspectionRequired('Source task evidence changed')
  if task in records.results:continue
  original=source_root/meta['outcome'];result=read_json(original);target=root/'evaluation-attempts/elastic-inherited'/original.parent.name
  if target.exists():raise InspectionRequired('Incomplete GPU migration directory')
  shutil.copytree(original.parent,target);result['episode_dir']=str(target);write_json(target/'outcome.json',result)
  write_json(target/'gpu-migration-provenance.json',{'source_outcome':str(original),'source_sha256':file_sha256(original),'manifest_sha256':spec['sha256'],'executed_again':False,'changed_fields':['episode_dir']})
  records.commit(rowmap[task],result)
 write_json(root/'gpu-migration-receipt.json',{'inherited':entry['count'],'manifest_sha256':spec['sha256'],'all_committed_positive_and_negative_tasks':True,'runtime_changes':sorted(changed)})
