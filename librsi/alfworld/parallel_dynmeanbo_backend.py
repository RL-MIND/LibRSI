"""Same model/adapter on three owned replicas; episode-index routing, unchanged search order."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time
from .dynmeanbo_backend import RemoteBackend
from .evaluation import OpenAICompletion
from .io import write
class ReplicaPool:
 def __init__(self,actors):self.actors=actors;self.actor=actors[0]
 def __call__(self,*args,**kwargs):return self.actor(*args,**kwargs)
 def lane(self,index):return self.actors[index%len(self.actors)]
 def check(self):return [a.check() for a in self.actors]
 def close(self):
  for a in self.actors:a.close()
class ParallelBackend(RemoteBackend):
 def __init__(self,*,endpoints,**kwargs):
  super().__init__(**kwargs);self.endpoints=list(endpoints);self.loaded={}
 def client(self,state):
  import httpx
  self.admit_services(self.endpoints)
  if self.identity==state['model']:return self.active
  for c in self.clients:c.close()
  self.clients=[]
  from modeling.initialization import adapter_identity
  hashes=adapter_identity(state['adapter_path']) if state.get('adapter_path') else None
  def bind(endpoint):
   deadline=time.monotonic()+1800
   while True:
    try:
     response=httpx.get(endpoint+'/models',timeout=5);response.raise_for_status();break
    except (httpx.ConnectError,httpx.ConnectTimeout,httpx.ReadTimeout):
     if time.monotonic()>deadline:raise RuntimeError('Replica readiness deadline exceeded: '+endpoint)
     time.sleep(5)
   if self.loaded.get(endpoint):
    response=httpx.post(endpoint+'/unload_lora_adapter',json={'lora_name':self.loaded[endpoint]},timeout=120);response.raise_for_status();del self.loaded[endpoint]
   if hashes:
    response=httpx.post(endpoint+'/load_lora_adapter',json={'lora_name':state['model'],'lora_path':state['adapter_path']},timeout=300);response.raise_for_status();self.loaded[endpoint]=state['model']
    receipt={'endpoint':endpoint,'model':state['model'],'path':state['adapter_path'],'sha256':hashes,'response':response.text}
    write(self.output/'adapter-loads'/state['model']/(endpoint.split(':')[2].split('/')[0]+'.json'),receipt)
   actor=OpenAICompletion(endpoint,state['model'],600,max_output_tokens=256);actor.check();return actor
  with ThreadPoolExecutor(max_workers=3) as pool:self.clients=list(pool.map(bind,self.endpoints))
  self.active=ReplicaPool(self.clients);self.identity=state['model'];return self.active
