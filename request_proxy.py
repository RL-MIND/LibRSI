"""Byte-preserving local inference recorder. No payload/token-budget modification."""
import argparse,hashlib,http.client,json,os,time,uuid
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
os.umask(0o077)
p=argparse.ArgumentParser();p.add_argument('--listen',type=int,required=True);p.add_argument('--upstream',type=int,required=True);p.add_argument('--output',type=Path,required=True);args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
def save(path,value):
 tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2));os.replace(tmp,path)
class Handler(BaseHTTPRequestHandler):
 def log_message(self,*a):pass
 def do_GET(self):self.forward(False)
 def do_POST(self):self.forward(True)
 def forward(self,post):
  data=self.rfile.read(int(self.headers.get('Content-Length','0'))) if post else None
  directory=None;started=time.time();record={};conn=None
  if post:
   directory=args.output/'requests'/uuid.uuid4().hex;directory.mkdir(parents=True)
   (directory/'request.json').write_bytes(data)
   record=dict(id=directory.name,started=started,path=self.path.split('?',1)[0].split('#',1)[0],request_sha256=hashlib.sha256(data).hexdigest(),status='in_flight',input_tokens=None,output_tokens=None)
   phase=args.output/'phase.json'
   if phase.exists():record['experiment_phase']=json.loads(phase.read_text())
   save(directory/'receipt.json',record)
  try:
   conn=http.client.HTTPConnection('127.0.0.1',args.upstream,timeout=1900)
   headers={'Content-Type':self.headers.get('Content-Type','application/json')}
   conn.request('POST' if post else 'GET',self.path,body=data,headers=headers);response=conn.getresponse()
   self.send_response(response.status)
   for k,v in response.getheaders():
    if k.lower() not in ('connection','transfer-encoding'):self.send_header(k,v)
   self.end_headers();chunks=[];client_alive=True
   output=(directory/'response.raw').open('wb') if post else None
   try:
    while True:
     part=response.read1(65536)
     if not part:break
     if output:output.write(part);output.flush();chunks.append(part)
     if client_alive:
      try:self.wfile.write(part);self.wfile.flush()
      except (BrokenPipeError,ConnectionResetError):client_alive=False
   finally:
    if output:output.close()
   if post:
    raw=b''.join(chunks);bodies=[]
    try:bodies=[json.loads(raw)]
    except (ValueError,UnicodeDecodeError):
     for line in raw.splitlines():
      if line.startswith(b'data: '):
       try:bodies.append(json.loads(line[6:]))
       except ValueError:pass
    for body in bodies:
     usage=body.get('usage')
     if usage:
      record.update(input_tokens=usage.get('prompt_tokens'),output_tokens=usage.get('completion_tokens'))
    record.update(status='complete' if response.status<400 else 'http_error',http_status=response.status,client_connected_at_end=client_alive,response_sha256=hashlib.sha256(raw).hexdigest())
  except BaseException as exc:
   if post:record.update(status='transport_error',error=type(exc).__name__)
   try:self.send_error(502,str(exc))
   except (BrokenPipeError,ConnectionResetError):pass
  finally:
   if conn:conn.close()
   if post:
    record.update(ended=time.time(),seconds=time.time()-started,usage_complete=record.get('input_tokens') is not None and record.get('output_tokens') is not None)
    save(directory/'receipt.json',record)
ThreadingHTTPServer(('127.0.0.1',args.listen),Handler).serve_forever()
