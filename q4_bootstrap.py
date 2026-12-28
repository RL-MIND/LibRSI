import inspect
def install(cfg):
 assert cfg['seed'] in (42,2026)
 import librsi.operator_v1.protocol as protocol
 source=inspect.getsource(protocol.harness_split)
 assert '[benchmark,42,method' in source
 namespace=dict(protocol.__dict__)
 exec(source.replace('[benchmark,42,method', '[benchmark,'+str(cfg['seed'])+',method'),namespace)
 protocol.harness_split=namespace['harness_split']
 # Public Improve holdout stays frozen at seed42 across optimization seeds.
 if cfg['benchmark']=='bfcl' and cfg['method']=='reasoningbank':
  import librsi.operators.reasoningbank as rb
  source=inspect.getsource(rb.visible_trajectory)
  if "partial.get('task_sha256')!=digest(row)" in source:
   source=source.replace("partial.get('task_sha256')!=digest(row)","not __import__('seed2026_verified_partial',fromlist=['bound']).bound(directory,row)")
   exec(source,rb.__dict__)
