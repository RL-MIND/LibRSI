"""Opt-in per-request Student routing; one drained request per physical lane."""
from contextlib import contextmanager
import json
from pathlib import Path
import threading
import time
from common import file_sha256, read_json
from infra import InspectionRequired, InfraError
from project_paths import output_path

_active=None
_guard=threading.Lock()
_local=threading.local()
_counter=0


def endpoint():return getattr(_local,'endpoint',None)


def settings(config):
 value=config.get('elastic_gpu_pool')
 if value is None:return None
 if (value.get('version')!=1 or type(value.get('version')) is not int
     or config.get('inference_mode')!='student_only' or config.get('workers') not in (2,3)
     or config.get('parallel_evaluation',{}).get('enabled') is not False):
  raise ValueError('Elastic GPU routing requires explicit Student-only, two/three-worker opt-in')
 spec=read_json(value['spec'])
 if file_sha256(value['spec'])!=value['sha256'] or spec.get('version')!=1:
  raise InspectionRequired('Elastic GPU topology changed')
 if not isinstance(spec.get('spares'),list) or not isinstance(spec.get('endpoints'),dict):
  raise ValueError('Explicit GPU lanes and endpoints required')
 lanes=[spec.get('primary_gpu'),*spec['spares']]
 endpoints=spec['endpoints']
 if (len(lanes)!=config['workers'] or any(type(g) is not int or g<0 for g in lanes)
     or len(set(lanes))!=len(lanes) or set(endpoints)!=set(map(str,lanes))
     or any(not isinstance(url,str) or not url.strip() for url in endpoints.values())
     or len(set(endpoints.values()))!=len(lanes)
     or spec['model']!=config['student']['name'] or spec['model_path']!=config['student']['path']
     or spec['context']!=config['serving_requirements']['student']['max_model_len']):
  raise ValueError('Elastic pool differs from the fixed physical Student topology')
 output_path(value['registry']);output_path(value['locks'])
 return value,spec


@contextmanager
def evaluation(config,state):
 global _active
 selected=settings(config)
 if selected is None:
  yield;return
 if not _guard.acquire(blocking=False):raise InspectionRequired('Nested elastic evaluation is unsupported')
 _active={'config':config,'state':state,'settings':selected[0],'spec':selected[1]}
 try:yield
 finally:_active=None;_guard.release()


@contextmanager
def request(payload,backend):
 global _counter
 active=_active
 if active is None or backend!='student':
  yield;return
 # Offline preparation and ordinary evaluation do not need POSIX file locks.
 # Import only after the Linux-only elastic routing protocol is activated.
 import fcntl
 config=active['config'];cfg=active['settings'];spec=active['spec'];start=time.monotonic()
 locks=output_path(cfg['locks']);locks.mkdir(parents=True,exist_ok=True)
 handle=None;chosen=None
 while chosen is None:
  registry=read_json(cfg['registry'])
  if registry.get('spec_sha256')!=cfg['sha256']:raise InspectionRequired('Elastic pool registry topology mismatch')
  lanes=[x for x in registry['lanes'] if x.get('active')]
  _counter+=1
  lanes=lanes[_counter%len(lanes):]+lanes[:_counter%len(lanes)] if lanes else []
  for lane in lanes:
   gpu=lane['gpu'];expected=spec['endpoints'].get(str(gpu))
   if type(gpu) is not int or not expected or lane['endpoint']!=expected:raise InspectionRequired('Unauthorized elastic endpoint')
   candidate=(locks/('gpu-'+str(gpu)+'.lock')).open('a')
   try:fcntl.flock(candidate,fcntl.LOCK_EX|fcntl.LOCK_NB)
   except BlockingIOError:candidate.close();continue
   fresh=read_json(cfg['registry'])
   if not any(x.get('active') and x['gpu']==gpu and x['endpoint']==expected for x in fresh['lanes']):
    candidate.close();continue
   try:
    from controller.service_admission import validate_receipt
    proof=validate_receipt(lane['ownership'])
    if proof['endpoint']!=expected or proof['model']!=spec['model']:
     raise InspectionRequired('Elastic service ownership mismatch')
   except BaseException:candidate.close();raise
   handle=candidate;chosen=lane;break
  if chosen is None:
   if time.monotonic()-start>1800:raise InfraError('Elastic pool admission timed out before dispatch')
   time.sleep(.025)
 previous=getattr(_local,'endpoint',None);_local.endpoint=chosen['endpoint']
 try:
  from modeling import client
  model=payload.get('model')
  adapter=active['state'].get('adapter_path') if model==active['state']['model'] else None
  client.ensure_served(model,adapter)
  client.verify_serving_profile(config['serving_requirements'])
  yield
 finally:
  _local.endpoint=previous
  handle.close()
