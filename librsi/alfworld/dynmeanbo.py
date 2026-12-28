"""Native verified Student data plus unchanged DynMeanBO recipe search.
BFCL synthetic function-call task generation is not imported into ALFWorld.
"""
import copy,json
from pathlib import Path
from .campaign import bootstrap,paired_gate
bootstrap()
from .io import read,write,digest,sha256
from .harness import initial,save
from .tasks import load,subset,verify_game
from .task_protocol import binding as protocol_binding
from .learning_samples import samples as _samples,validate_pool as _validate_pool
samples,validate_pool=_samples,_validate_pool
from .dynmeanbo_backend import Services,RemoteBackend
from .evaluation import OpenAICompletion
from librsi.api import Context,OperatorResult
from librsi.operators.dynmeanbo import DynMeanBOModel,assert_student_only
from librsi.operators.rerest_samples import readiness
from controller.state_assets import fingerprint
from learning.ordered_pool import load as load_pool,save as save_pool

class Runtime:
 def __init__(self,services,context):self.s,self.c=services,context
 def prior(self,prompt,directory,seed):
  s,c=self.s,self.c;s.backend.client(c.state);space=c.config['recipe_space']
  def obj(p):return {'type':'object','properties':p,'required':list(p),'additionalProperties':False}
  schema=obj({'preferred_recipe':obj({k:{'type':'number','minimum':space[k]['min'],'maximum':space[k]['max']} for k in ('learning_rate','failure_weight')}),'sigma':{'type':'array','minItems':2,'maxItems':2,'items':{'type':'number','minimum':.05,'maximum':.5}},'rationale':{'type':'string','minLength':1,'maxLength':2000}})
  if c.config.get('protocol')=='operator-v1':
   fields={}
   for k,spec in space.items():
    fields[k]={'type':'integer','enum':spec} if isinstance(spec,list) else {'type':'integer' if spec['type']=='int' else 'number','minimum':spec['min'],'maximum':spec['max']}
   schema=obj({'preferred_recipe':obj(fields),'sigma':{'type':'array','minItems':4,'maxItems':4,'items':{'type':'number','minimum':.05,'maximum':.5}},'rationale':{'type':'string','minLength':1,'maxLength':2000}})
  client=OpenAICompletion(s.backend.api_base,c.state['model'],1800,max_output_tokens=8192);s.costs['model_calls']+=1;s.costs['proposal_calls']+=1;s.flush()
  try:
   message,usage,h=client([{'role':'user','content':prompt}],seed=seed,temperature=0,directory=directory,timeout=1800,response_format={'type':'json_schema','json_schema':{'name':'dynmeanbo_prior','strict':True,'schema':schema}})
   write(Path(directory)/'completion.json',{'message':message,'usage':usage,'request_sha256':h})
   for f,k in (('prompt_tokens','input_tokens'),('completion_tokens','output_tokens')):
    value=usage.get(f)
    if type(value) is int and value>=0:s.costs[k]+=value
    else:s.costs['usage_complete']=False
   s.flush()
   if usage['finish_reason']!='stop':return {'generation_failure':'incomplete'}
   return message['content']
  except Exception:s.costs['usage_complete']=False;s.flush();raise
  finally:client.close()
 def train_recipe(self,recipe,directory,binding):
  c=self.c
  if sha256(c.state['data_path'])!=binding['pool_sha256'] or fingerprint(c.state)!=binding['parent_assets']:raise ValueError('Fixed accepted parent assets changed')
  try:candidate,info=self.s.train(c.state,c.state['data_path'],directory,recipe)
  except Exception:
   if (Path(directory)/'health-rejection.json').exists():return {'candidate':None,'reason':'training_health_rejected','metadata':read(Path(directory)/'health-rejection.json')}
   raise
  return {'candidate':candidate,'metadata':info,'assets':fingerprint(candidate)}

class ALFWorldDynMeanBO(DynMeanBOModel):
 domain='alfworld'
 def improve(self,c,services):
  assert_student_only(c.config)
  if not self.available(c).available:raise ValueError('Accepted and qualified pool required for Model round')
  return self.search(c,Runtime(services,c),services)

def pool_contract(cfg,initial_ids):return {'qualification':cfg['qualification'],'data_training':cfg['data_training'],'initial_ids':initial_ids}

def data_round(c,s,*,runtime=None):
 samples,validate_pool=(runtime.samples,runtime.validate_pool) if runtime else (_samples,_validate_pool)
 cfg=c.config;root=Path(c.workdir)/'native-data';records=load_pool(c.state['data_path']) if c.state.get('data_path') else [];initial_ids={v['sample_id'] for v in records};seen=set(initial_ids)
 rows=sorted(c.improve_rows,key=lambda r:digest([c.seed,c.iteration,r['task_id']]))[:cfg['data_tasks']]
 counts={};attempted=0
 for index,row in enumerate(rows):
  base=root/f'task-{index:03d}'/'baseline';result=s.execute(row,c.state,base,seed=c.seed,temperature=0);attempted+=1
  if result['resolved']:new=samples(row,base)
  else:
   counts.update({label:counts.get(label,0)+1 for label in result['failure_labels']});new=[]
   for attempt in range(cfg['data_training']['max_task_attempts']):
    path=root/f'task-{index:03d}'/f'student-retry-{attempt:02d}'
    retry=s.execute(row,c.state,path,seed=c.seed+attempt+1,temperature=.7,failed_episode=base);attempted+=1
    if retry['resolved']:new=samples(row,path,failed_episode=base);break
  for sample in new:
   if sample['sample_id'] not in seen:seen.add(sample['sample_id']);records.append(sample)
  ready=readiness(records,initial_ids,pool_contract(cfg,initial_ids))
  write(root/'progress.json',{'processed_tasks':index+1,'episodes':attempted,'samples':len(records),'readiness':ready,'failure_counts':counts})
  if ready['ready'] and len(records)-len(initial_ids)>=cfg['data_training']['min_new_samples']:break
 validate_pool(records,c.improve_rows)
 ready=readiness(records,initial_ids,pool_contract(cfg,initial_ids));meta={'method':('WebShop' if runtime else 'ALFWorld')+'-native-verified-student-data','native_task_generation':False,'sources':['student_replay','student_retry'],'oracle':'native_environment_success_and_deterministic_action_replay','readiness':ready,'samples':len(records),'new_samples':len(records)-len(initial_ids),'failure_counts':counts}
 write(root/'summary.json',meta)
 if not ready['ready'] or meta['new_samples']<cfg['data_training']['min_new_samples']:return OperatorResult(reason='native_data_unqualified',metadata=meta)
 pool=root/'pool.jsonl';save_pool(pool,records);parent={**c.state,'data_path':str(pool),'data_version':c.state['data_version']+1}
 candidate,info=s.train(parent,pool,root/'training',c.state.get('recipe') or cfg['training'])
 return OperatorResult(candidate,{**meta,'training':info})

def prepare(config,partition,data_root,*,runtime=None):
 task_load,task_subset,task_verify=(runtime.load,runtime.subset,runtime.verify_game) if runtime else (load,subset,verify_game)
 operator_type=runtime.Operator if runtime else ALFWorldDynMeanBO
 cfg=read(config)
 if set(cfg['subsets'])!={'improve','selection','audit'}:raise ValueError('DynMeanBO search cannot access sealed_test or unknown roles')
 if any(v is not None and (type(v) is not int or v<1) for v in cfg['subsets'].values()):raise ValueError('Invalid role subset sizes')
 if cfg['rounds']!=6 or cfg['method']!='dynmeanbo':raise ValueError('Fixed six-round DynMeanBO protocol required')
 parallel=cfg.get('parallel_evaluation')
 if parallel is not None and (not isinstance(parallel,dict) or set(parallel)!={'workers'} or type(parallel['workers']) is not int or not 1<=parallel['workers']<=12):raise ValueError('DynMeanBO parallel evaluation requires 1 to 12 workers')
 replicas=cfg.get('replica_api_bases')
 if replicas is not None and (not isinstance(replicas,list) or not replicas or any(not isinstance(p,str) or not p.startswith(('http://','https://')) for p in replicas) or len(set(replicas))!=len(replicas) or cfg['api_base'] not in replicas):raise ValueError('Distinct explicit replicas must include the primary endpoint')
 protocol=cfg.get('data_admission')
 if protocol is not None and protocol!={'version':2,'mode':'native_verified_qualified_pool_independent_of_weight_gate'}:raise ValueError('Unknown data admission protocol')
 cfg.update(iterations=6,operators=['data','model'],inference_mode='student_only',teacher=None,data_service=None,user_simulator=None,dynmeanbo_student_data={'version':1,'solver_sources':['student_retry']})
 cfg['librsi']={'selector':{'name':'librsi.selectors.dynmeanbo:AlternatingDataModel'},'operators':{'model':{'name':'librsi.operators.dynmeanbo:DynMeanBOModel'},'data':{'name':'decico_data'}}}
 if cfg.get('protocol')=='operator-v1':
  cfg.update(operators=['model'])
  if cfg.get('data_admission'):raise ValueError('HP-only cannot independently admit Data')
 if not str(cfg['training'].get('gpu','')).strip():raise ValueError('Explicit training GPU required')
 assert_student_only(cfg)
 from .task_protocol import selector
 task_subset=selector(cfg,task_subset,domain=getattr(runtime,'__package__','librsi.alfworld').rsplit('.',1)[-1])
 rows={};manifest=None
 for role,size in cfg['subsets'].items():
  source,manifest=task_load(partition,role);rows[role]=task_subset(source,size)
  if not rows[role]:raise ValueError("Empty role: "+role)
  for row in rows[role]:task_verify(row,data_root)
 if cfg.get('protocol')=='operator-v1':
  from librsi.operator_v1.protocol import common_holdout,SPACE,INITIAL_RECIPE
  if cfg['seed']!=42 or cfg['operator'].get('n_initial')!=2 or cfg['operator'].get('trials')!=6 or cfg['operator'].get('rho')!=.5:raise ValueError('Fixed operator-v1 HP budgets')
  if cfg['recipe_space']!=SPACE:raise ValueError('Shared four-dimensional space required')
  cfg['_operator_v1_hp_panel']=common_holdout(rows['improve'])
  cfg['fixed_improve']={'validation':[r['split_group'] for r in cfg['_operator_v1_hp_panel']]}
  from librsi.operator_v1.hp import validate_pool as check_pool
  if not cfg.get('hp_public_pool'):raise ValueError('Frozen HP public pool must be prepared first')
  check_pool(load_pool(cfg['hp_public_pool']),cfg['_operator_v1_hp_panel'],lambda rs:readiness(rs,set(),{**pool_contract(cfg,set()),'validation_groups':cfg['fixed_improve']['validation']})['ready'])
 operator_type(**cfg['operator'])
 return cfg,rows,manifest


from librsi.experiment_timing import timed_experiment


@timed_experiment
def run(config,partition,data_root,output,*,python,env_python,check=False,runtime=None):
 prepare_run=runtime.prepare if runtime else prepare
 make_initial,save_artifact=(runtime.initial,runtime.save) if runtime else (initial,save)
 service_type=runtime.Services if runtime else Services
 operator_type=runtime.Operator if runtime else ALFWorldDynMeanBO
 sample_validate=runtime.validate_pool if runtime else validate_pool
 collect=runtime.data_round if runtime else data_round
 cfg,rows,manifest=prepare_run(config,partition,data_root)
 if check:return {'task_protocol':protocol_binding(cfg),'complete':True,'method':'dynmeanbo','data_admission':cfg.get('data_admission'),'role_counts':{k:len(v) for k,v in rows.items()},'model_calls':0,'training_runs':0}
 from librsi.operator_v1.readiness import require_live_readiness
 require_live_readiness(cfg)
 from modeling.training_backend import bind
 bind(cfg)
 output=Path(output).resolve();output.mkdir(parents=True,exist_ok=False)
 state={'model':cfg['student']['name'],'harness':save_artifact(make_initial(),output/'harnesses'),'data_version':0,'adapter_path':None,'data_path':None,'recipe':cfg['training']}
 if cfg.get('protocol')=='operator-v1':state.update(data_path=cfg['hp_public_pool'])
 backend_cls=runtime.RemoteBackend if runtime else RemoteBackend
 if cfg.get('replica_api_bases'):
  from .parallel_dynmeanbo_backend import ParallelBackend
  backend_cls=runtime.ParallelBackend if runtime else ParallelBackend
 backend=backend_cls(api_base=cfg['api_base'],base=cfg['student']['path'],model=cfg['student']['name'],gpu=str(cfg['training']['gpu']),python=python,settings=cfg['backend'],output=output,ownership_receipts=cfg.get('student_service_ownership'),**({'endpoints':cfg['replica_api_bases']} if cfg.get('replica_api_bases') else {}))
 s=service_type(backend=backend,rows=rows['improve'],model=state['model'],data_root=data_root,output=output,env_python=env_python,config=cfg,env_seed=manifest['seed'])
 write(output/'run.json',{'task_protocol':protocol_binding(cfg),'config':cfg,'partition_sha256':sha256(Path(partition)/'manifest.json'),'rows_sha256':{k:digest(v) for k,v in rows.items()},'role_counts':{k:len(v) for k,v in rows.items()},'schedule':(['model']*6 if cfg.get('protocol')=='operator-v1' else ['data','model']*3),'data_domain_adapter':'native verified Student replay/correction, no BFCL synthetic tasks','source_sha256':{str(p.relative_to(Path(__file__).resolve().parents[2])):sha256(p) for p in [*Path(__file__).parent.glob('*.py'), *(Path(runtime.__file__).parent.glob('*.py') if runtime else [])]}})
 write(output/'state.json',state);events=[];report={'task_protocol':protocol_binding(cfg),'complete':False,'status':'running','method':'DynMeanBO-'+('WebShop' if runtime else 'ALFWorld')+'-student-only','rounds':6};operator=operator_type(**cfg['operator'])
 try:
  for role in ('selection','audit'):s.evaluate(state,output/('audit-initial' if role=='audit' else 'baseline-'+role),rows[role])
  for iteration in range(6):
   directory=output/f'round-{iteration:03d}';c=Context(copy.deepcopy(state),{},copy.deepcopy(rows['improve']),cfg,iteration,cfg['seed'],directory);s.context=c
   if iteration%2==1 and not state.get('data_path') and not cfg.get('data_admission'):
    report.update(status='paused_requires_accepted_data',next_iteration=iteration,reason='Model round cannot use a rejected/unqualified data pool');break
   if iteration%2==0 and cfg.get('protocol')!='operator-v1':outcome=collect(c,s)
   else:
    ready=readiness(load_pool(state['data_path']),set(),pool_contract(cfg,set())) if state.get('data_path') else {'ready':False}
    c.model_qualification={**ready,'qualified':ready['ready']}
    availability=operator.available(c)
    outcome=operator.improve(c,s) if availability.available else OperatorResult(reason=availability.reason)
   event={'iteration':iteration,'operator':'data' if iteration%2==0 and cfg.get('protocol')!='operator-v1' else 'model','parent':copy.deepcopy(state),'accepted':False,'reason':outcome.reason,'search':outcome.metadata}
   if outcome.candidate is not None:
    candidate=outcome.candidate
    if candidate['harness']!=state['harness']:raise ValueError('DynMeanBO cannot change Harness')
    if (iteration%2 or cfg.get('protocol')=='operator-v1') and candidate['data_path']!=state['data_path']:raise ValueError('Model trial changed accepted pool')
    event['candidate']=candidate
    for role in ('selection',):
     parent=s.evaluate(state,directory/(role+'-parent'),rows[role]);child=s.evaluate(candidate,directory/(role+'-candidate'),rows[role]);event[role]=paired_gate(parent,child,rows[role])
     if not event[role]['pass']:event['reason']=role+'_not_improved';break
    else:event.update(accepted=True,reason='selection_improved')
   if cfg.get('data_admission'):
    from .component_data_admission import transition
    proposal=None;pool=directory/'native-data/pool.jsonl'
    if iteration%2==0 and pool.exists():
     records=load_pool(pool);sample_validate(records,rows['improve']);old_ids={v['sample_id'] for v in load_pool(state['data_path'])} if state.get('data_path') else set()
     ready=readiness(records,old_ids,pool_contract(cfg,old_ids));new_samples=sum(v['sample_id'] not in old_ids for v in records)
     if ready['ready'] and new_samples>=cfg['data_training']['min_new_samples']:proposal={'qualified':True,'verified':True,'data_path':str(pool),'data_version':state['data_version']+1,'pool_sha256':sha256(pool),'readiness':ready,'new_samples':new_samples}
    state,flags=transition(state,outcome.candidate,event['operator'],data_proposal=proposal,model_pass=event['accepted']);event.update(flags,data_proposal=proposal,protocol='componentwise-data-admission-v2')
   elif event['accepted']:state=copy.deepcopy(event['candidate'])
   write(directory/'decision.json',event);write(output/'state.json',state)
   audit=s.evaluate(state,directory/'audit',rows['audit']);event['audit']={'task_success_rate':audit['task_success_rate'],'used_for_decision':False};write(directory/'decision.json',event);events.append(event);write(output/'events.json',events)
  else:
   final=s.evaluate(state,output/'audit-final',rows['audit']);report.update(complete=True,status='completed',audit_success_rate=final['task_success_rate'])
 except Exception as exc:
  report.update(status='aborted',error={'type':type(exc).__name__,'message':str(exc)});raise
 finally:
  backend.close()
  if hasattr(s,'close_environments'):s.close_environments()
  report.update(last_committed_state=state,costs=s.costs,accepted_rounds=sum(v['accepted'] for v in events),data_admitted_rounds=sum(v.get('data_accepted',False) for v in events));write(output/'summary.json',report)
 return report
