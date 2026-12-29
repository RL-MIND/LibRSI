"""Uniform six-round operator-v1 Data and HP runner with durable decisions and audits."""
import argparse,copy,json,os,sys,time,hashlib,fcntl,traceback
from pathlib import Path
os.umask(0o077)
ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);ap.add_argument('--output',required=True);ap.add_argument('--check',action='store_true');ap.add_argument('--smoke',action='store_true');a=ap.parse_args()
cfg=json.loads(Path(a.config).read_text());root=Path(__file__).resolve().parent;sys.path[:0]=[str(root),str(root/'decico_rsi')]
from q4_bootstrap import install
if not __debug__:raise RuntimeError('Run without -O to preserve protocol checks')
from librsi.operator_v1.configure import source_hash
if cfg['source_sha256']!=source_hash(root.resolve()):raise ValueError('Source changed after configuration')
# BFCL reads this endpoint once, when common is first imported.
if cfg['benchmark'] == 'bfcl':
 os.environ['DECICO_RSI_API_BASE'] = cfg['api_base']
from modeling.student import bind_environment
bind_environment(cfg)
install(cfg)
from librsi.operator_v1.data import atomic
from librsi.operator_v1.protocol import digest,strict_pairs,summarize,harness_split,task_fingerprint,COUNTS
from librsi.api import Context
out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
lock=(out/'run.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
bench=cfg['benchmark'];method=cfg['method'];rows={role:[json.loads(l) for l in Path(cfg['partitions'][role]).read_text().splitlines() if l.strip()] for role in ['improve','selection','audit']}
assert tuple(len(rows[k]) for k in ('improve','selection','audit'))==COUNTS[bench]
assert cfg['seed'] in (42,2026) and cfg['rounds']==6 and cfg['parallel_evaluation']=={'workers':8}
from q4_learning_bridge import setup
service,operator,artifact,hpath,evaluate,backend=setup(cfg,rows,out)
from librsi.operator_v1.protocol import METHODS,INITIAL_RECIPE
kind=METHODS[method]
initial=dict(model=cfg['student']['name'],harness=str(hpath),adapter_path=None,data_path=None,data_version=0)
if kind=='hp':initial.update(data_path=cfg['hp_public_pool'],recipe=copy.deepcopy(INITIAL_RECIPE))
manifest={'config_sha256':digest(cfg),'rows_sha256':{k:digest(v) for k,v in rows.items()},'initial_harness_sha256':digest(artifact),'weight_manifest_sha256':cfg['weight_manifest_sha256'],'source_sha256':cfg['source_sha256'],'seed':cfg['seed']}
manifest_path=out/'manifest.json'
if manifest_path.exists():assert json.loads(manifest_path.read_text())==manifest
else:atomic(manifest_path,manifest)
phasepath=Path(cfg['request_ledger'])/'phase.json'
def phase(name,iteration=-1,state=None):atomic(phasepath,dict(phase=name,iteration=iteration,state_sha256=digest(state) if state else None,run_id=cfg['run_id']))
def measure(state,rs,directory,stage,iteration=-1):
 phase(stage,iteration,state);summary=evaluate(state,directory,rs)
 assert summary.get('complete') is True,'Incomplete native evaluation'
 results=summary['results'];strict_pairs(results,results,rs)
 mapped={str(r['task_id']):r for r in results}
 normalized=[]
 for row in rs:
  v=copy.deepcopy(mapped[str(row['task_id'])]);v.update(run_id=cfg['run_id'],benchmark=bench,method=method,seed=cfg['seed'],iteration=iteration,phase=stage,partition_sha256=digest(rs),state_sha256=digest(state),category=row['category'],split_group=row['split_group'],repeat_id=0)
  normalized.append(v)
 atomic(directory/'paired-outcomes.json',normalized)
 return normalized
from librsi.operator_v1.trace import identities,reconcile
from librsi.operator_v1.release import validate_run
validate_run(cfg,rows)
if a.smoke:
 service.context=Context(copy.deepcopy(initial),{},copy.deepcopy(rows['improve']),cfg,0,cfg['seed'],out/'smoke')
 chosen=[]
 for cat in sorted({r['category'] for r in rows['improve']}):chosen.append(next(r for r in rows['improve'] if r['category']==cat))
 directory=out/'native-smoke';phase('preflight-native-execution',-1,initial)
 summary=evaluate(initial,directory,chosen);assert summary['complete']
 strict_pairs(summary['results'],summary['results'],chosen)
 # Replay the same immutable native evaluation: no new inference allowed.
 before=len(list(Path(cfg['request_ledger']).glob('requests/*/receipt.json')))
 again=evaluate(initial,directory,chosen)
 after=len(list(Path(cfg['request_ledger']).glob('requests/*/receipt.json')))
 assert digest(summary['results'])==digest(again['results']) and before==after
 if not before:
  raise RuntimeError('No request receipts. Check the proxy and use a fresh smoke output directory.')
 atomic(out/'SMOKE.json',dict(native_interfaces_verified=True,receipt_resume_verified=True,paired_audit_verified=True,
   request_cost_capture_verified=before>0,smoke_tasks=len(chosen),calls_after_cache_replay=after-before))
 print('SMOKE_OK',cfg['run_id'],len(chosen),flush=True);raise SystemExit
if a.check:
 assert kind in ('data','hp')
 if kind=='hp':
  from librsi.operator_v1.hp import validate_pool
  from librsi.operators.rerest_samples import readiness
  pool=[json.loads(l) for l in Path(cfg['hp_public_pool']).read_text().splitlines() if l.strip()]
  held=set(cfg['_operator_v1_validation_groups']);gradient=[s for s in pool if s['split_group'] not in held]
  validate_pool(gradient,cfg['_operator_v1_hp_panel'],lambda rs: readiness(pool,set(),{'qualification':cfg['qualification'],'data_training':{'min_new_verified_train_samples':0},'validation_groups':sorted(held)})['ready'])
 atomic(out/'CHECK.json',dict(status='static_validated',manifest=manifest,rounds=6,model_calls=0));print('CHECK_OK',cfg['run_id'],flush=True);raise SystemExit
receipt=json.loads(Path(cfg['learning_readiness_receipt']).read_text())
required=('training_smoke_verified','partitions_frozen','source_verified','base_weights_verified','native_interfaces_verified','paired_audit_verified','request_cost_capture_verified','receipt_resume_verified')
if not receipt.get('launch_authorized') or any(receipt.get(k) is not True for k in required):raise RuntimeError('Learning readiness incomplete')
if receipt['source_sha256']!=cfg['source_sha256']:raise RuntimeError('Code changed since validation')
started=out/'FIRST_STARTED.json'
if not started.exists():atomic(started,dict(time=time.time(),pid=os.getpid()))
state=copy.deepcopy(initial);checkpoint=out/'controller.json'
if checkpoint.exists():
 current=json.loads(checkpoint.read_text());state=current['state'];operator.load_state_dict(current['operator_state']);completed=current['completed']
else:completed=0
try:
 atomic(out/'STATUS.json',dict(status='running',phase='initial_audit',completed_rounds=completed,pid=os.getpid()))
 if not (out/'audit-initial/paired-outcomes.json').exists():measure(initial,rows['audit'],out/'audit-initial','audit-initial')
 for iteration in range(completed,6):
  round_start=time.monotonic()
  directory=out/f'round-{iteration:03d}';directory.mkdir(parents=True,exist_ok=True)
  ctx=Context(copy.deepcopy(state),{},copy.deepcopy(rows['improve']),cfg,iteration,cfg['seed'],directory)
  service.context=ctx;service.round_proposals=0
  ctx.model_qualification={'qualified':kind=='hp'}
  ctx.qualification=copy.deepcopy(cfg['qualification'])
  ctx._legacy={'recipe_history':[],'model_policy':{'recipe_space':cfg['recipe_space']},'q':cfg['qualification']}
  if bench=='alfworld':ctx.alf_services=service
  if bench=='webshop':ctx.benchmark_services=service
  proposal_path=directory/'proposal.json'
  if proposal_path.exists():
   proposal=json.loads(proposal_path.read_text());operator.load_state_dict(proposal['operator_state'])
  else:
   phase('operator-improve',iteration,state)
   try:result=operator.improve(ctx,service)
   except Exception as exc:
    from controller.assistance_protocol import TrainingHealthRejected
    from operators.model_rsi import EffectiveDataRejected
    if not isinstance(exc,(TrainingHealthRejected,EffectiveDataRejected)):raise
    from librsi.api import OperatorResult
    result=OperatorResult(reason=type(exc).__name__,metadata={'error':str(exc),'native_observed_training_rejection':True})
   proposal=dict(parent=state,candidate=result.candidate,metadata=result.metadata,reason=result.reason,operator_state=operator.state_dict())
   atomic(proposal_path,proposal)
  assert proposal['parent']==state
  decision_path=directory/'decision.json'
  if decision_path.exists():event=json.loads(decision_path.read_text())
  else:
   candidate=proposal['candidate'];event=dict(nominated=candidate is not None,candidate_sha256=digest(candidate) if candidate is not None else None,parent_sha256=digest(state),iteration=iteration,parent=state,candidate=candidate,accepted=False,reason=proposal['reason'] or 'not_nominated')
   if candidate is not None:
    before=measure(state,rows['selection'],directory/'selection-parent','selection-parent',iteration)
    after=measure(candidate,rows['selection'],directory/'selection-candidate','selection-candidate',iteration)
    event['selection']=strict_pairs(before,after,rows['selection'])
    event.update(accepted=event['selection']['accepted'],reason='selection_accepted' if event['selection']['accepted'] else 'selection_rejected')
   event['formal_state']=candidate if event['accepted'] else state;event['formal_state_sha256']=digest(event['formal_state'])
   event['retained_assets']=identities(event['formal_state'],cfg)
   event['rule']='wins > losses'
   atomic(decision_path,event)
  reconcile(event,proposal,state,cfg)
  state=event['formal_state'];audit=measure(state,rows['audit'],directory/'audit','audit-formal',iteration)
  event['audit']=dict(state_sha256=digest(state),metrics=summarize(audit,rows['audit'],bench),used_for_decision=False);atomic(decision_path,event)
  atomic(directory/'elapsed.json',dict(attempt_seconds=time.monotonic()-round_start))
  atomic(checkpoint,dict(state=state,operator_state=operator.state_dict(),completed=iteration+1))
  atomic(out/'STATUS.json',dict(status='running',completed_rounds=iteration+1,pid=os.getpid(),last_commit=time.time()))
  print('ROUND_COMMITTED',cfg['run_id'],iteration+1,event['accepted'],flush=True)
 atomic(out/'STATUS.json',dict(status='complete',completed_rounds=6,ended=time.time(),state=state));print('COMPLETE',flush=True)
except BaseException as exc:
 atomic(out/'STATUS.json',dict(status='needs_reconciliation',error=repr(exc),traceback=traceback.format_exc(),time=time.time(),pid=os.getpid()))
 raise
finally:
 if hasattr(service,'close_environments'):service.close_environments()
