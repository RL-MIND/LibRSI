"""Initial agent HP pool; frozen seed42, no SFT, no Selection/Audit access."""
from pathlib import Path
import os
os.umask(0o077)
import json,sys,time,argparse,copy
from concurrent.futures import ThreadPoolExecutor
root=Path(__file__).parent;sys.path[:0]=[str(root),str(root/'decico_rsi')]
p=argparse.ArgumentParser();p.add_argument('--config');p.add_argument('--output');a=p.parse_args();cfg=json.loads(Path(a.config).read_text());out=Path(a.output);bench=cfg['benchmark']
from q4_bootstrap import install
if not __debug__:raise RuntimeError('Run without -O to preserve protocol checks')
from librsi.operator_v1.configure import source_hash
if cfg['source_sha256']!=source_hash(root.resolve()):raise ValueError('Source changed after configuration')
from modeling.student import bind_environment
bind_environment(cfg)
install(cfg)
target=178 if cfg["benchmark"]=="webshop" else 64
from librsi.operator_v1.protocol import common_holdout,digest
from librsi.operator_v1.data import atomic,content_id
from librsi.api import Context
from q4_learning_bridge import setup
from librsi.experiment_timing import ExperimentTimer
rows={r:[json.loads(l) for l in Path(cfg['partitions'][r]).read_text().splitlines() if l.strip()] for r in ['improve','selection','audit']}
# Only Improve rows are passed to the preparation service; outer evaluation is never invoked.
service,operator,artifact,hpath,evaluate,backend=setup(cfg,rows,out)
state=dict(model=cfg['student']['name'],adapter_path=None,harness=str(hpath),data_path=None,data_version=0);service.context=Context(state,{},rows['improve'],cfg,0,42,out)
if bench=='bfcl':from librsi.operators.rerest_samples import samples as compile_samples
else:
 import importlib
 compile_samples=importlib.import_module('librsi.'+bench+'.learning').samples
from transformers import AutoTokenizer
from modeling.train import encode_example
tokenizer=AutoTokenizer.from_pretrained(cfg['student']['path'],local_files_only=True)
held=common_holdout(rows['improve']);heldgroups={r['split_group'] for r in held};training_rows=[r for r in rows['improve'] if r['split_group'] not in heldgroups]
phase=Path(cfg['request_ledger'])/'phase.json';atomic(phase,dict(phase='hp-common-preparation',benchmark=bench,seed=42,initial_adapter=None,model=cfg['student']['name']))
progress=out/'collection.json';pool={};completed=set()
if progress.exists():
 z=json.loads(progress.read_text());pool={content_id(s):s for s in z['samples']};completed=set(z['completed'])
def order(items,cycle):
 buckets={}
 for row in sorted(items,key=lambda r:digest(['operator-v1',42,bench,cycle,r['task_id']])):buckets.setdefault(row['category'],[]).append(row)
 values=[]
 while any(buckets.values()):
  for c in sorted(buckets):
   if buckets[c]:values.append(buckets[c].pop(0))
 return values

def collect(row,cycle):
 key=f'{cycle}:{row["task_id"]}'
 if key in completed:return key,[]
 episode=out/'episodes'/str(cycle)/row['task_id'];seed=int(digest([42,bench,cycle,row['task_id']])[:8],16)%2**31
 def execute(directory,seed,failed=None):
  kwargs=dict(seed=seed,temperature=.7,failed_episode=failed)
  if failed and bench!='bfcl':kwargs['assistance']='dynmeanbo_native_retry_v1'
  return service.rerest_execute(row,state,directory,**kwargs)
 value=execute(episode/'direct',seed);samples=[]
 if value['resolved']:samples=compile_samples(row,episode/'direct')
 else:
  for attempt in range(2):
   d=episode/f'repair-{attempt}';fixed=execute(d,seed+1+attempt,episode/'direct')
   if fixed['resolved']:samples=compile_samples(row,d,failed_episode=episode/'direct');break
 return key,samples

def select(train,val):
 # Same deterministic coverage freezer as the original repaired ALF public pool.
 labeled=sorted([s for s in train if s.get('failure_labels')],key=lambda s:digest(['operator-v1',42,'hp-pool-evidence',content_id(s)]));selected=[labeled[0]];seen={labeled[0]['task']['task_id']};buckets={}
 for s in train:buckets.setdefault(s['category'],{}).setdefault(s['task']['task_id'],[]).append(s)
 orders={c:sorted(tasks,key=lambda t:digest(['operator-v1',42,'hp-pool-task',t])) for c,tasks in buckets.items()}
 while len(seen)<16:
  changed=False
  for cat in sorted(orders):
   while orders[cat] and orders[cat][0] in seen:orders[cat].pop(0)
   if orders[cat]:
    tid=orders[cat].pop(0);selected.append(min(buckets[cat][tid],key=lambda s:digest(['operator-v1',42,'hp-pool-sample',content_id(s)])));seen.add(tid);changed=True
    if len(seen)==16:break
  if not changed:raise RuntimeError('Insufficient public-pool task coverage')
 chosen={content_id(s) for s in selected}
 for s in sorted(train,key=lambda s:digest(['operator-v1',42,'hp-pool-fill',content_id(s)])):
  if len(selected)>=target:break
  if content_id(s) not in chosen:selected.append(s);chosen.add(content_id(s))
 return selected+sorted(val,key=lambda s:digest(['operator-v1',42,'hp-pool-loss-validation',content_id(s)]))[:8]
try:
 with ExperimentTimer(out):
  ready=False;cycle=0
  while not ready:
   sequence=order(training_rows,cycle)
   for pos in range(0,len(sequence),7):
    batch=sequence[pos:pos+7]+[held[(pos//7+cycle)%len(held)]]
    with ThreadPoolExecutor(max_workers=8) as executor:
     for key,candidates in executor.map(lambda row:collect(row,cycle),batch):
      for sample in candidates:
       try:encode_example(tokenizer,sample,16384)
       except ValueError:continue
       pool.setdefault(content_id(sample),sample)
      completed.add(key);atomic(progress,dict(samples=list(pool.values()),completed=sorted(completed)))
    train=[s for s in pool.values() if s['split_group'] not in heldgroups];val=[s for s in pool.values() if s['split_group'] in heldgroups];tasks={s['task']['task_id'] for s in train};labels=sorted({f for s in train for f in s.get('failure_labels',[])})
    atomic(out/'STATUS.json',dict(status='collecting',training_samples=len(train),validation_samples=len(val),training_tasks=len(tasks),failure_labels=labels,episodes=len(completed),time=time.time()));print('POOL_PROGRESS',bench,len(train),len(val),len(tasks),labels,flush=True)
    if len(train)>=target and len(tasks)>=16 and labels and len(val)>=8:ready=True;break
   cycle+=1
  frozen=select(train,val)
  if bench=='bfcl':
   from learning.trajectories import validate_pool
   validate_pool(frozen,rows['improve'])
  else:service.pool_validator(frozen,rows['improve'],role='student')
  from librsi.operators.rerest_samples import readiness
  qualification={'min_samples':target,'min_tasks':16,'min_domains':1,'min_failure_types':1};contract={'qualification':qualification,'data_training':{'min_new_verified_train_samples':0},'validation_groups':sorted(heldgroups)}
  assert readiness(frozen,set(),contract)['ready']
  from learning.ordered_pool import save
  save(out/'pool.jsonl',frozen)
  gradient=[s for s in frozen if s['split_group'] not in heldgroups];val=[s for s in frozen if s['split_group'] in heldgroups]
  import hashlib
  report=dict(status='ready',model=cfg['student']['name'],benchmark=bench,seed=42,initial_adapter=None,gradient_training_ids=[s['sample_id'] for s in gradient],loss_validation_ids=[s['sample_id'] for s in val],behavior_panel=held,validation_groups=sorted(heldgroups),training_samples=len(gradient),training_tasks=len({s['task']['task_id'] for s in gradient}),failure_labels=sorted({f for s in gradient for f in s.get('failure_labels',[])}),pool_sha256=hashlib.sha256((out/'pool.jsonl').read_bytes()).hexdigest(),ended=time.time(),both_hp_methods_must_use_same_pool=True,both_seeds_use_same_frozen_pool=True,selection_version=f'coverage-{target}-plus-8-v1',preparation_cost_separate=True,all_preparation_cost_must_be_reported=True)
  atomic(out/'READY.json',report);atomic(out/'STATUS.json',dict(status='ready',time=time.time(),**{k:report[k] for k in ['training_samples','training_tasks','failure_labels']}));print('POOL_READY',bench,flush=True)
except BaseException:
 import traceback
 atomic(out/'STATUS.json',dict(status='needs_reconciliation',traceback=traceback.format_exc(),time=time.time()));raise
finally:
 if hasattr(service,'close_environments'):service.close_environments()
