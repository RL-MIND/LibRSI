"""Native methods/evaluators/trainer, one owned sleeping vLLM service per GPU."""
import copy,importlib,json,os,subprocess,time,urllib.request,types
from pathlib import Path

def setup(cfg,rows,out):
 from common import digest,read_json,write_json,file_sha256
 from librsi.operator_v1.protocol import METHODS,DATA_RECIPE
 from librsi.api import OperatorResult
 bench=cfg['benchmark'];method=cfg['method'];kind=METHODS[method]
 from modeling.student import bind_environment
 bind_environment(cfg)
 from controller.call_meter import CallMeter,activate
 meter_context=activate(CallMeter(out/'native-call-meter.json',None));meter_context.__enter__()
 class Backend:
  def __init__(self):
   self.settings=cfg['backend'];self.api_base=cfg['api_base'];self.clients={};self.loaded=None
   self.python=cfg['train_python'];self.gpu=str(cfg['gpu']);self.base=cfg['student']['path'];self.model=cfg['student']['name']
  def served(self,state):
   from modeling import client
   client.ensure_served(state['model'],state.get('adapter_path'))
  def client(self,state):
   self.served(state)
   if state['model'] not in self.clients:
    from librsi.webshop.parallel import SingleEndpointPool
    self.clients[state['model']]=SingleEndpointPool(self.api_base,state['model'],600)
   pool=self.clients[state['model']]
   class Bound:
    actor=pool.actor
    def __call__(self,*args,**kwargs):
     limit=kwargs.pop('max_output_tokens',256)
     if limit not in (256,8192):raise ValueError('Unfrozen output budget')
     return (pool.actor if limit==256 else pool.proposer)(*args,**kwargs)
    def lane(self,i):return self.actor
    def close(self):pass
   return Bound()
  def train(self,state,pool,directory,*,role,recipe,contract,seed):
   from modeling.initialization import resolve,adapter_identity
   from controller.assistance_protocol import TrainingHealthRejected
   from operators.model_rsi import EffectiveDataRejected
   directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
   initial=resolve(state,{'initialization':'latest_accepted'});contract={**contract,'failure_priorities':sorted(contract.get('failure_priorities',[]))}
   identity=dict(parent=state,pool_sha256=file_sha256(pool),recipe=recipe,contract=contract,seed=seed,initialization=initial)
   request=directory/'training-request.json'
   if request.exists():assert read_json(request)==identity,'Training inputs changed'
   else:write_json(request,identity)
   result=directory/'training/result.json';process=directory/'trainer-process.json'
   if result.exists():
    record=read_json(process);assert record.get('returncode')==0,'Uncertain completed trainer'
   else:
    if process.exists():
     record=read_json(process)
     rejection=directory/'training/health-rejection.json'
     if rejection.exists() and record.get('returncode',0)>0:raise TrainingHealthRejected(recipe,read_json(rejection))
     raise RuntimeError('Interrupted native training requires checkpoint reconciliation: '+str(directory))
    cp=directory/'effective-contract.json';write_json(cp,contract)
    command=[self.python,'-B',str(Path(__file__).parent/'decico_rsi/modeling/train.py'),'--base',self.base,'--pool',str(pool),'--output',str(directory/'training'),'--effective-data-contract',str(cp),'--initialization-json',json.dumps(initial),'--lr',str(recipe['learning_rate']),'--batch',str(recipe['effective_batch_size']),'--epochs',str(recipe['epochs']),'--failure-weight',str(recipe.get('failure_weight',1.)),'--data-mixture','uniform' if kind=='data' else 'failure_weighted','--failure-priorities',','.join(contract['failure_priorities']),'--source-weights',json.dumps({bench:1.}),'--max-length','16384','--seed',str(seed),'--gpu-min-free-mb','60000','--gpu-training-reserve-mb','8192','--gpu-wait-minutes','2']
    write_json(directory/'invocation.json',dict(argv=command,gpu=self.gpu,role=role))
    upstream='http://127.0.0.1:'+str(cfg['upstream_port'])
    def post(path):
     with urllib.request.urlopen(urllib.request.Request(upstream+path,data=b'',method='POST'),timeout=180) as f:return f.read()
    metrics=urllib.request.urlopen(upstream+'/metrics',timeout=10).read().decode()
    for line in metrics.splitlines():
     if line.startswith(('vllm:num_requests_running','vllm:num_requests_waiting')):assert float(line.split()[-1])==0,'Own service is busy'
    began=time.time();record=dict(started=began,request_sha256=digest(identity),owner_pid=os.getpid())
    try:
     post('/sleep?level=1');write_json(directory/'service-sleep.json',dict(time=time.time(),port=cfg['upstream_port'],owner_run=cfg['run_id']))
     env={**os.environ,'CUDA_VISIBLE_DEVICES':self.gpu}
     with (directory/'training.log').open('ab') as log:
      p=subprocess.Popen(command,cwd=Path(__file__).parent,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
      record.update(pid=p.pid);write_json(process,record)
      try:code=p.wait(timeout=cfg['backend']['training_timeout'])
      except subprocess.TimeoutExpired:
       p.terminate()
       try:code=p.wait(timeout=60)
       except subprocess.TimeoutExpired:p.kill();code=p.wait(timeout=30)
       record.update(returncode=code,timed_out=True,ended=time.time());write_json(process,record)
       raise RuntimeError('Training wall limit exceeded; child terminated before inference restore')
     record.update(returncode=code,ended=time.time());write_json(process,record)
     if code:
      rejection=directory/'training/health-rejection.json';rejected=directory/'training/data-rejection.json'
      if rejection.exists():raise TrainingHealthRejected(recipe,read_json(rejection))
      if rejected.exists():raise EffectiveDataRejected(recipe,read_json(rejected))
      raise RuntimeError('Native trainer failed; inspect '+str(directory/'training.log'))
    finally:
     post('/wake_up');write_json(directory/'service-restored.json',dict(time=time.time(),port=cfg['upstream_port']))
   info=read_json(result);adapter=info['adapter']['path'];hashes=adapter_identity(adapter)
   assert all(info['adapter']['sha256'].get(k)==v for k,v in hashes.items())
   assert info['health']['adapter_moved'] and info['recipe']['actual_optimizer_steps']>=1 and info['initialization']==initial
   name=bench+'-'+role+'-'+digest([str(directory),hashes])[:16]
   return {**state,'model':name,'adapter_path':adapter,'recipe':recipe},info
 backend=Backend()
 if bench=='bfcl':
  from librsi.services import Services
  from harness.manager import initial_artifact,save_version
  from evaluation.runner import evaluate as native_eval
  service=Services(None);artifact=initial_artifact();hpath=save_version(out/'harnesses',artifact)
  def evaluate(state,directory,rs):
   from controller.call_meter import phase
   with phase('execution'):return native_eval(rs,state,cfg,directory)
  from librsi.operators.rerest import ReReSTData
  from librsi.operators.toolgrad import ToolGradData
  from librsi.operators.llambo import LLAMBOModel
  types_={'rerest':ReReSTData,'toolgrad':ToolGradData,'llambo':LLAMBOModel}
 else:
  runtime=importlib.import_module('librsi.'+bench+'.learning');h=importlib.import_module('librsi.'+bench+'.harness')
  service=runtime.Services(backend=backend,rows=rows['improve'],model=cfg['student']['name'],data_root=cfg['data_root'],output=out,env_python=cfg['env_python'],config=cfg,env_seed=cfg['seed'])
  service.api_base=cfg['api_base'];service.resume_evaluations=True;
  from librsi.alfworld.toolgrad import SceneBackend
  SceneBackend.completion_options={'max_output_tokens':8192}
  artifact=h.initial();hpath=h.save(artifact,out/'harnesses');types_=runtime.operator_types()
  def evaluate(state,directory,rs):return service.evaluate(state,directory,rs)
  # Native sampling is called directly, so it must take actor (256), not proposer (8192).
  native_execute=service.rerest_execute
  def execute(row,state,directory,**kw):
   binding=dict(row_sha256=digest(row),state_sha256=digest(state),options=kw);directory=Path(directory)
   seal=directory/'operator-v1-binding.json'
   if (directory/'outcome.json').exists() and seal.exists():
    assert read_json(seal)==binding
    outcome=read_json(directory/'outcome.json');assert outcome.get('complete') and not outcome.get('error')
    service.replay_runner(directory,service.data_root,env_python=service.env_python)
    return outcome
   if directory.exists():raise RuntimeError('Incomplete native collection episode requires reconciliation: '+str(directory))
   value=native_execute(row,state,directory,**kw);write_json(seal,binding);return value
  service.rerest_execute=execute
 def train(state,pool,directory,*,role,recipe,settings):
  from learning.ordered_pool import load
  from librsi.operators.rerest_samples import readiness
  records=load(pool)
  if bench!='bfcl':service.pool_validator(records,rows['improve'],role=role)
  else:
   if role=='reflector':
    from librsi.operators.rerest_samples import validate_sample
    allowed={('bfcl',str(row['task_id'])):row for row in rows['improve']}
    for sample in records:validate_sample(sample,allowed,role='reflector')
   else:
    from learning.trajectories import validate_pool
    validate_pool(records,rows['improve'])
  qualification=cfg['qualification'] if kind=='hp' else dict(min_samples=settings['min_samples'],min_tasks=settings['min_tasks'],min_domains=1,min_failure_types=0)
  supervision=(bench+'_'+role) if bench!='bfcl' else ('rerest_'+role if method=='rerest' else 'toolgrad_student' if method=='toolgrad' else 'rerest_student')
  initial_ids=[]
  progress=Path(pool).parent/'progress.json'
  if progress.exists():initial_ids=read_json(progress).get('initial_ids',[])
  contract=dict(qualification=qualification,data_training={'min_new_verified_train_samples':128 if kind=='data' and role=='student' else 0},initial_ids=initial_ids,training_role='data' if kind=='data' else 'model',supervision_role=supervision,validation_groups=service.context.config.get('_operator_v1_validation_groups',[]),failure_priorities=sorted({f for s in records for f in s.get('failure_labels',[])}))
  ready=readiness(records,set(initial_ids),contract)
  write_json(Path(directory).parent/(Path(directory).name+'-qualification.json'),ready)
  if not ready['ready']:raise ValueError('Native supervision is unqualified: '+str(ready))
  return backend.train(state,pool,directory,role=role,recipe=recipe,contract=contract,seed=cfg['seed'])
 def rerest_train(state,pool,directory,*,role,settings):return train(state,pool,directory,role=role,recipe={k:settings[k] for k in ('learning_rate','effective_batch_size','epochs')}|{'failure_weight':1.},settings=settings)
 def toolgrad_train(state,pool,directory,*,settings):return rerest_train(state,pool,directory,role='student',settings=settings)
 def recipe_train(recipe,directory,**kw):
  from librsi.operator_v1.runtime import invoke_training
  c=service.context
  return invoke_training(c,recipe,directory,lambda:train(c.state,c.state['data_path'],directory,role='student',recipe=recipe,settings=cfg['qualification_settings']))
 service.rerest_train=rerest_train;service.toolgrad_train=toolgrad_train;service.train_recipe=recipe_train
 if bench!='bfcl':
  def llambo_complete(payload,directory,*,seed):
   c=service.context;backend.served(c.state)
   from librsi.webshop.evaluation import OpenAICompletion
   client=OpenAICompletion(cfg['api_base'],c.state['model'],1800,max_output_tokens=8192)
   try:
    msg,usage,sha=client([{'role':'system','content':'Optimize the declared Student LoRA recipe. Predictions are estimates. Return only requested JSON.'},{'role':'user','content':json.dumps(payload)}],seed=seed,temperature=.7,directory=directory,timeout=1800,response_format={'type':'json_object'})
    write_json(Path(directory)/'completion.json',dict(message=msg,usage=usage,request_sha256=sha))
    if usage.get('finish_reason')!='stop':return ''
    return msg.get('content','')
   finally:client.close()
  service.llambo_complete=llambo_complete
 class DynRuntime:
  def __init__(self,c):self.context=c
  def prior(self,prompt,directory,seed):
   if bench=='bfcl':
    from librsi.operators.dynmeanbo_services import DynMeanServices
    return DynMeanServices(self.context).prior(prompt,directory,seed)
   from librsi.alfworld.dynmeanbo import Runtime
   return Runtime(service,self.context).prior(prompt,directory,seed)
  def train_recipe(self,recipe,directory,binding):
   from controller.state_assets import fingerprint
   from controller.assistance_protocol import TrainingHealthRejected
   from operators.model_rsi import EffectiveDataRejected
   c=self.context;assert file_sha256(c.state['data_path'])==binding['pool_sha256'] and fingerprint(c.state)==binding['parent_assets']
   try:candidate,info=train(c.state,c.state['data_path'],directory,role='student',recipe=recipe,settings=cfg['qualification_settings'])
   except (TrainingHealthRejected,EffectiveDataRejected) as exc:return dict(candidate=None,reason=type(exc).__name__,metadata={'error':str(exc)})
   return dict(candidate=candidate,metadata=info,assets=fingerprint(candidate))
 if method=='dynmeanbo':
  from librsi.operators.dynmeanbo import DynMeanBOModel,assert_student_only
  class Dyn(DynMeanBOModel):
   domain=bench
   def improve(self,c,services):
    assert_student_only(c.config)
    if not self.available(c).available:return OperatorResult(reason=self.available(c).reason)
    return self.search(c,DynRuntime(c),services)
  types_['dynmeanbo']=Dyn
 operator=types_[method](**cfg['operator'])
 return service,operator,artifact,hpath,evaluate,backend
