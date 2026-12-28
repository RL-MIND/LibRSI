"""Dedicated GPU3 training and method-owned GPU2 adapter inference."""
import copy
from pathlib import Path
from .campaign import bootstrap,Services as BaseServices
bootstrap()
from .learning_backend import Backend
from .evaluation import OpenAICompletion,run_episode,replay
from .learning_samples import samples,validate_pool,failure_context,assisted_messages
from .io import write,read,digest,sha256

class Pool:
 def __init__(self,client):self.actor=client
 def __call__(self,*args,**kwargs):return self.actor(*args,**kwargs)
 def lane(self,index):return self.actor
 def check(self):return self.actor.check()
 def close(self):self.actor.close()

class RemoteBackend(Backend):
 def __init__(self,*,api_base,ownership_receipts=None,**kwargs):
  super().__init__(**kwargs);self.api_base=api_base;self.loaded=None;self.clients=[]
  self.ownership_receipts=ownership_receipts
 def admit_services(self,endpoints):
  from controller.service_admission import validate_receipt
  receipts=self.ownership_receipts if isinstance(self.ownership_receipts,list) else [self.ownership_receipts]
  if len(receipts)!=len(endpoints) or not all(receipts):raise ValueError('Fresh method-owned Student service receipts required')
  for path,endpoint in zip(receipts,endpoints):
   proof=validate_receipt(path)
   if proof['endpoint'].rstrip('/')!=endpoint.rstrip('/') or proof['model']!=self.model:raise ValueError('Service ownership endpoint/model mismatch')
 def client(self,state):
  import httpx
  self.admit_services([self.api_base])
  if self.identity==state['model']:return self.active
  for c in self.clients:c.close()
  self.clients=[]
  if self.loaded:
   r=httpx.post(self.api_base+'/unload_lora_adapter',json={'lora_name':self.loaded},timeout=120);r.raise_for_status();self.loaded=None
  if state.get('adapter_path'):
   from modeling.initialization import adapter_identity
   identity=adapter_identity(state['adapter_path'])
   r=httpx.post(self.api_base+'/load_lora_adapter',json={'lora_name':state['model'],'lora_path':state['adapter_path']},timeout=300);r.raise_for_status();self.loaded=state['model']
   write(self.output/'adapter-loads'/state['model']/'receipt.json',{'model':state['model'],'path':state['adapter_path'],'sha256':identity,'response':r.text})
  actor=OpenAICompletion(self.api_base,state['model'],600,max_output_tokens=256)
  actor.check();self.clients.append(actor);self.active=Pool(actor);self.identity=state['model'];return self.active
 def close(self):
  # The GPU2 server is dedicated to this method and stays alive during GPU3 training.
  for c in self.clients:c.close()
  self.clients=[];self.active=None;self.identity=None

class Services(BaseServices):
 sample_validator=staticmethod(lambda *a,**kw:validate_pool(*a,**kw))
 failure_builder=staticmethod(lambda *a,**kw:failure_context(*a,**kw))
 assistance_builder=staticmethod(lambda *a,**kw:assisted_messages(*a,**kw))
 replay_runner=staticmethod(lambda *a,**kw:replay(*a,**kw))
 def __init__(self,*,backend,**kwargs):
  super().__init__(client=None,**kwargs);self.backend=backend;self.rows=kwargs['rows'];self.context=None
  self.costs.update(training_runs=0,training_seconds=0,sampled_episodes=0)
 def evaluate(self,state,directory,rows):
  old=self.model;self.model=state['model'];self.client=self.backend.client(state)
  try:return super().evaluate(state,directory,rows)
  finally:self.model=old
 def execute(self,row,state,directory,*,seed,temperature,failed_episode=None):
  if row['split_role']!='improve' or self.allowed.get(row['task_id'])!=digest(row):raise ValueError('Native data source outside Improve')
  old=self.model;self.model=state['model'];artifact=self.read_harness(state);self.model=old
  client=self.backend.client(state).actor;failure=self.failure_builder(row,failed_episode) if failed_episode else None;calls=[]
  def complete(messages,**kw):
   actual=self.assistance_builder(messages,failure,'dynmeanbo_native_retry_v1') if failure else messages
   response,usage,h=client(actual,**kw);calls.append({'clean_messages':copy.deepcopy(messages),'messages':copy.deepcopy(actual),'response':response,'usage':usage,'model':state['model'],'request_sha256':h});write(Path(directory)/'rerest-calls.json',calls);return response,usage,h
  result=self.episode_runner(row,data_root=self.data_root,output=directory,completion=complete,model=state['model'],model_seed=seed,env_seed=self.env_seed,env_python=self.env_python,harness=artifact,**{**self.config['execution'],'temperature':temperature})
  write(Path(directory)/'rerest-calls.json',calls);write(Path(directory)/'rerest-binding.json',{'row_sha256':digest(row),'model':state['model'],'data_root':str(Path(self.data_root).resolve()),'seed':seed,'temperature':temperature,'failed_episode':str(Path(failed_episode).resolve()) if failed_episode else None,'assistance':'dynmeanbo_native_retry_v1' if failed_episode else None})
  for k in ('model_calls','input_tokens','output_tokens','environment_steps'):self.costs[k]+=result[k]
  self.costs['sampled_episodes']+=1;self.costs['usage_complete'] &= result['usage_complete'];self.flush()
  if not result['complete']:raise RuntimeError('Unscored native episode: '+str(result.get('error')))
  self.replay_runner(directory,self.data_root,env_python=self.env_python);return result
 def train(self,state,pool,directory,recipe):
  from learning.ordered_pool import load
  records=load(pool);self.sample_validator(records,self.rows)
  from librsi.operators.rerest_samples import readiness
  contract={'qualification':self.config['qualification'],'data_training':{'min_new_verified_train_samples':self.config['data_training']['min_new_verified_train_samples']},'initial_ids':[],'supervision_role':self.domain+'_student','failure_priorities':sorted({f for s in records for f in s.get('failure_labels',[])})}
  ready=readiness(records,set(),contract);write(Path(directory).parent/'readiness.json',ready)
  if not ready['ready']:raise ValueError('Pool is unqualified: '+str(ready))
  self.costs['training_runs']+=1;self.flush()
  candidate,info=self.backend.train(state,pool,directory,role='student',recipe=recipe,contract=contract,seed=self.config['seed'])
  self.costs['training_seconds']+=info.get('seconds',0);self.flush();return candidate,info
