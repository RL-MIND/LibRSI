"""Hash-bound recovery of unaffected complete pre-optimization evaluations."""
from copy import deepcopy
from pathlib import Path
from common import digest, file_sha256, read_json, write_json
from controller.state_assets import fingerprint
from controller.frozen_campaign import verify
from infra import InspectionRequired

ALLOWED = {'controller/decision_router.py','controller/evaluation_records.py',
 'controller/sealed_evaluation_recovery.py','modeling/service_probe.py',
 'modeling/reliability_protocol.py','controller/completed_task_recovery.py',
 'benchmarks/bfcl_solver.py','benchmarks/repair.py','learning/source_provenance.py',
 'librsi/operators/student_data_routing.py','evaluation/runner.py',
 'modeling/client.py','modeling/elastic_gpu_pool.py','controller/gpu_pool_recovery.py'}
KEYS = ['selection', 'iterations/000/improve'] + [
 'baseline-audit/iteration-audit-'+str(i)+'/evaluation' for i in range(3)]


def comparable(config):
 c=deepcopy(config)
 for k in ('data','completed_task_recovery','sealed_evaluation_recovery'):c.pop(k,None)
 if c.get('serving_backend',{}).get('receipt_dirs'):
  c['serving_backend']['receipt_dirs']={r:'<verified-worker>' for r in c['serving_backend']['receipt_dirs']}
 return c


def checked_summary(root):
 root=Path(root)
 pointer=read_json(root/'evaluation-complete.json')
 for name,sha in pointer.get('evidence_sha256',{}).items():
  p=(root/name).resolve()
  if Path(name).is_absolute() or not p.is_relative_to(root.resolve()) or file_sha256(p)!=sha:
   raise InspectionRequired('Inherited evaluation evidence changed')
 path=(root/pointer['summary']).resolve()
 if not path.is_relative_to(root.resolve()) or file_sha256(path)!=pointer['sha256']:
  raise InspectionRequired('Inherited summary changed')
 result=read_json(path)
 if (result.get('complete') is not True or result.get('total')!=len(result['results'])
     or any(r.get('error') for r in result['results'])
     or result['resolved']!=sum(bool(r['resolved']) for r in result['results'])
     or result['score']!=result['resolved']/len(result['results'])):
  raise InspectionRequired('Inherited evaluation is incomplete or inconsistent')
 return result,pointer


def build_manifest(campaign,destination):
 source=Path(campaign).resolve();config=verify(source);run=source/'run'
 state=read_json(run/'baseline.json')['state']
 if state.get('recipe') is not None or state.get('adapter_path') or state.get('data_path'):
  raise ValueError('Only pre-optimization recovery is supported')
 f=run/'controller-state.json'
 if f.exists() and (read_json(f).get('history') or read_json(f).get('training_pool')):
  raise ValueError('Cannot reset a committed optimization context')
 selection=list((run/'selection').glob('*/evaluation-complete.json'))
 if len(selection)!=1:raise ValueError('Expected one completed initial Selection')
 roots={'selection':selection[0].parent};roots.update({key:run/key for key in KEYS[1:]})
 entries={}
 for key,root in roots.items():
  summary,pointer=checked_summary(root)
  entries[key]={'source':str(root),'complete_sha256':file_sha256(root/'evaluation-complete.json'),
   'request_sha256':read_json(root/'evaluation-request.json')['request_sha256'],
   'count':summary['total'],'resolved':summary['resolved']}
 doc={'version':1,'source_campaign':str(source),'state':state,
      'state_assets':fingerprint(state),'evaluations':entries,
      'config_sha256':file_sha256(source/'config.json'),
      'frozen_plan_sha256':file_sha256(source/'frozen-plan.json'),
      'source_manifest_sha256':file_sha256(source/'source-manifest.json'),
      'partition_manifest_sha256':file_sha256(Path(config['data'])/'manifest.json'),
      'note':'All five complete evaluations inherited, including all negative outcomes; no reroll.'}
 write_json(destination,doc)
 return {'version':1,'manifest':str(Path(destination).absolute()),'sha256':file_sha256(destination)}


def recover(rows,state,config,output):
 spec=config.get('sealed_evaluation_recovery')
 if not spec:return None
 output=Path(output).resolve()
 if output.parent.name=='selection' and output.parent.parent.name=='run':key='selection';run=output.parents[1]
 else:
  key=None;run=None
  for candidate in KEYS[1:]:
   parts=Path(candidate).parts
   if output.parts[-len(parts):]==parts:
    key=candidate;run=output.parents[len(parts)-1];break
 if key is None:return None
 if spec.get('version')!=1 or file_sha256(spec['manifest'])!=spec['sha256']:
  raise InspectionRequired('Sealed evaluation recovery manifest changed')
 doc=read_json(spec['manifest']);source=Path(doc['source_campaign']);entry=doc['evaluations'][key]
 for name,field in [('config.json','config_sha256'),('frozen-plan.json','frozen_plan_sha256'),('source-manifest.json','source_manifest_sha256')]:
  if file_sha256(source/name)!=doc[field]:raise InspectionRequired('Original campaign changed')
 old=verify(source)
 if comparable(config)!={**comparable(old),**{k:v for k,v in config.items() if k in ('_temperature','_attempt')}}:
  raise InspectionRequired('Recovery changes experimental settings')
 if file_sha256(Path(config['data'])/'manifest.json')!=doc['partition_manifest_sha256']:
  raise InspectionRequired('Recovery partition changed')
 a,b=deepcopy(state),deepcopy(doc['state']);a.pop('harness',None);b.pop('harness',None)
 if a!=b or fingerprint(state)!=doc['state_assets']:return None
 old_hash=read_json(source/'source-manifest.json')['sha256'];new_hash=read_json(run.parent/'source-manifest.json')['sha256']
 changed={k for k in old_hash.keys()|new_hash.keys() if old_hash.get(k)!=new_hash.get(k)}
 from modeling.generation_failure import policy
 amendment=policy()
 allowed=ALLOWED | (set(amendment['runtime_changes']) if amendment else set())
 if not changed or changed-allowed:raise InspectionRequired('Recovery runtime changes exceed the audited repair')
 original_config={**deepcopy(old),**{k:v for k,v in config.items() if k in ('_temperature','_attempt')}}
 original_id=digest({'rows':rows,'state':doc['state'],'assets':doc['state_assets'],'config':original_config})
 root=Path(entry['source'])
 if original_id!=entry['request_sha256'] or file_sha256(root/'evaluation-complete.json')!=entry['complete_sha256']:
  raise InspectionRequired('Original evaluation input identity changed')
 summary,pointer=checked_summary(root)
 if [(r['domain'],str(r['task_id'])) for r in rows]!=[(r['domain'],str(r['task_id'])) for r in summary['results']]:
  raise InspectionRequired('Inherited task rows changed')
 new_id=digest({'rows':rows,'state':state,'assets':fingerprint(state),'config':config})
 receipt={'version':1,'source':str(root),'manifest_sha256':spec['sha256'],
 'original_request_sha256':original_id,'request_sha256':new_id,
 'original_summary_sha256':pointer['sha256'],'total':summary['total'],
 'positive_and_negative_outcomes_retained':True,'executed_again':False,
 'runtime_changes':sorted(changed),'original_costs_retained_in_parent':True}
 if (output/'inherited-evaluation.json').exists():
  previous=read_json(output/'inherited-evaluation.json')
  if previous!=receipt:
   # Preserve the original evaluation receipt/result under an explicit code-only amendment.
   comparable_receipt={**receipt,'runtime_changes':previous.get('runtime_changes')}
   if (not amendment or previous!=comparable_receipt
       or not set(previous.get('runtime_changes',[])).issubset(allowed)):
    raise InspectionRequired('Recovery receipt changed')
   write_json(output/'generation-amendment-verification.json',{
    'original_receipt_sha256':file_sha256(output/'inherited-evaluation.json'),
    'current_runtime_changes':sorted(changed),'original_result_unchanged':True,
    'generation_amendment_version':amendment['version']})
   receipt=previous
 else:
  if output.exists() and any(output.iterdir()):raise InspectionRequired('Recovery output is not empty')
  output.mkdir(parents=True,exist_ok=True);write_json(output/'inherited-evaluation.json',receipt)
 result={**summary,'evaluation_request_sha256':new_id,'recovery_provenance':receipt}
 if (output/'summary.json').exists():
  if read_json(output/'summary.json')!=result:raise InspectionRequired('Inherited local summary changed')
 else:write_json(output/'summary.json',result)
 return result
