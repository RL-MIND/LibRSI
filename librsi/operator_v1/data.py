"""Checkpointed effective-sample accounting; tokenizer and native verifier are required.
A zero-yield batch is a completed batch, never a reason to train or end a round.
"""
import json
import os
import unicodedata
from pathlib import Path
from .protocol import digest

def atomic(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp')
    with tmp.open('w',encoding='utf-8') as f:
        json.dump(value,f,ensure_ascii=False,sort_keys=True);f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)

def normalized(value):
    if isinstance(value,str):return unicodedata.normalize('NFC',value).replace('\r\n','\n').strip()
    if isinstance(value,list):return [normalized(v) for v in value]
    if isinstance(value,dict):return {k:normalized(v) for k,v in value.items()}
    return value

def content_id(sample):
    return digest([sample['split_group'],normalized({'messages':sample['messages'],'tools':sample.get('tools')}),normalized(sample['target'])])

class Collector:
    def __init__(self,directory,*,method,iteration,parent,validation_groups,verify,encode):
        if method not in ('rerest','toolgrad'):raise ValueError('Not a Data method')
        self.path=Path(directory)/'collection.json';self.method=method;self.iteration=iteration
        self.verify,self.encode=verify,encode
        self.parent_ids={content_id(s) for s in parent};self.holdout=set(validation_groups)
        self.binding=digest(dict(method=method,iteration=iteration,parent=parent,validation_groups=sorted(self.holdout)))
        self.doc=json.loads(self.path.read_text()) if self.path.exists() else dict(binding=self.binding,batches={},eligible={},rejections=[],reflector_trained=False,repair_complete=False,seal=None)
        if self.doc['binding']!=self.binding:raise ValueError('Collection binding changed')
        self.persist()
    def persist(self):atomic(self.path,self.doc)
    def batch(self,batch_id,request,samples,receipts):
        identity=digest(dict(request=request,samples=samples,receipts=receipts))
        previous=self.doc['batches'].get(str(batch_id))
        if previous:
            if previous['sha256']!=identity:raise ValueError('Batch replay changed')
            return
        if self.doc['seal'] is not None:raise ValueError('No batches after sealed quota')
        accepted=0
        for sample in samples:
            sid=content_id(sample)
            reason=None
            if sample['split_group'] in self.holdout:reason='validation_only'
            elif sid in self.parent_ids or sid in self.doc['eligible']:reason='duplicate'
            elif not self.verify(sample):reason='native_verification_failed'
            else:
                # Must use the exact trainer tokenizer and completion mask, not
                # a character heuristic or an unrelated tokenizer.
                encoded=self.encode(sample)
                if not encoded.get('tokenizer_sha256'):raise ValueError('Tokenizer identity missing')
                if (encoded.get('input_tokens',0)+encoded.get('target_tokens',0)>16384
                    or encoded.get('target_tokens',0)<1 or not encoded.get('completion_only')):
                    reason='invalid_effective_encoding'
                else:
                    self.doc['eligible'][sid]=dict(sample=sample,sample_id=sid,encoding=encoded,batch=batch_id)
                    accepted+=1
            if reason:self.doc['rejections'].append(dict(sample_id=sid,reason=reason,batch=batch_id))
        self.doc['batches'][str(batch_id)]=dict(sha256=identity,request=request,receipts=receipts,added=accepted)
        # Re-ReST must perform repair for every newly added batch before stopping.
        if self.method=='rerest':self.doc['repair_complete']=False
        self.persist()
    def reflector(self,*,trained,repair_complete,checkpoint_receipt):
        if self.method!='rerest':raise ValueError('Reflector only for Re-ReST')
        if self.doc['reflector_trained'] and not trained:raise ValueError('Cannot untrain reflector')
        self.doc.update(reflector_trained=trained,repair_complete=repair_complete,reflector_receipt=checkpoint_receipt)
        self.persist()
    def ready(self):
        return len(self.doc['eligible'])>=128 and (self.method=='toolgrad' or
            (self.doc['reflector_trained'] and self.doc['repair_complete']))
    def seal(self):
        if not self.ready():raise ValueError('Continue collecting; stopping conditions unmet')
        selected=sorted(self.doc['eligible'],key=lambda sid:digest([42,self.iteration,sid]))[:128]
        if self.doc['seal'] is not None and self.doc['seal']!=selected:raise ValueError('Training manifest changed')
        self.doc['seal']=selected;self.persist()
        return [self.doc['eligible'][sid] for sid in selected]
    def check_consumed(self,consumed_new_ids):
        expected=self.doc['seal']
        if expected is None or len(consumed_new_ids)!=128 or set(consumed_new_ids)!=set(expected):
            raise ValueError('Trainer must consume exactly the 128 sealed new IDs')
