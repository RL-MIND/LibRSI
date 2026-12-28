"""Native Data method staging for operator-v1; no changes to native validation.
Services must bind the exact trainer tokenizer via operator_v1_encode and verify
native samples via their origin-specific verifier. Missing bindings fail closed.
"""
import copy,json,os
from pathlib import Path
from .data import Collector,atomic,content_id
from .protocol import common_holdout,digest,DATA_RECIPE
from .sampling import batch_rows

def run(operator,c,services):
    from common import read_jsonl,write_json,write_jsonl,file_sha256
    from .runtime import invoke_training
    from librsi.api import OperatorResult
    from librsi.operators.rerest_samples import readiness
    from learning.ordered_pool import save,load
    required=('operator_v1_encode','operator_v1_verify_sample')
    if any(not callable(getattr(services,k,None)) for k in required):
        raise RuntimeError('operator-v1 requires native tokenizer/verification bindings before Data execution')
    method=c.config['method'];benchmark=c.improve_rows[0]['domain'];root=Path(c.workdir)/('operator-v1-'+method)
    root.mkdir(parents=True,exist_ok=True)
    old=load(c.state['data_path']) if c.state.get('data_path') else []
    if method=='toolgrad' and benchmark=='bfcl':
        from librsi.operators.toolgrad_simulator_catalog import environments
        source=environments();groups=sorted({r['split_group'] for r in source},key=lambda g:digest(['operator-v1',42,g]))
        held=set(groups[:max(1,len(groups)//8)])
    else:
        source=c.improve_rows;held={r['split_group'] for r in common_holdout(source)}
    train=[r for r in source if r['split_group'] not in held];val=[r for r in source if r['split_group'] in held]
    c.config['training']['max_length']=16384
    if hasattr(services,'backend'):services.backend.settings['max_length']=16384
    c.config['fixed_improve']={'validation':sorted(held)}
    c.config['_operator_v1_validation_groups']=sorted(held)
    collector=Collector(root,method=method,iteration=c.iteration,parent=old,validation_groups=held,
                        verify=services.operator_v1_verify_sample,encode=services.operator_v1_encode)
    document=root/'stages.json'
    state=json.loads(document.read_text()) if document.exists() else dict(batches={},reflector=None,reflector_pool=[],all_failures=[])
    def persist():atomic(document,state)
    previous=operator._state.get('reflector') if method=='rerest' else None
    reflector=copy.deepcopy(previous['state']) if previous else {**copy.deepcopy(c.state),
        'model':operator.reflector_base_model(c) if method=='rerest' else c.state['model'],
        'adapter_path':None,'data_path':None,'data_version':0}
    if previous:
        if file_sha256(previous['pool']) != previous['pool_sha256']:raise ValueError('Private reflector pool changed')
        state['reflector_pool']=load(previous['pool'])
    if state['reflector']:reflector=state['reflector']
    batch=0
    while True:
        entry=state['batches'].setdefault(str(batch),dict(samples=[],failures=[],complete=False))
        where=root/f'batch-{batch:06d}';selected=batch_rows(train,val,benchmark=benchmark,method=method,iteration=c.iteration,batch=batch)
        if not entry['complete']:
            seed=int(digest([42,c.iteration,batch,method])[:8],16)%2**31
            if method=='toolgrad':
                settings=dict(operator.settings,workflows=50 if benchmark=='bfcl' else 12,steps=10 if benchmark=='bfcl' else 4)
                c.config['_operator_v1_workflow_rows']=selected
                generated,metrics=operator.generate(services,where/'generation',catalog_path=operator.catalog_path,
                    catalog_sha256=operator.catalog_sha256,settings=settings,seed=seed)
                entry.update(samples=generated,metrics=metrics,complete=True)
            else:
                k=3 if benchmark=='bfcl' else 2
                entry['samples']=[];entry['failures']=[]
                for row_index,row in enumerate(selected):
                    good=[];bad=[]
                    for attempt in range(k):
                        episode=where/'sampling'/str(row_index)/str(attempt)
                        result=services.rerest_execute(row,c.state,episode,seed=seed+row_index*k+attempt,temperature=operator.temperature)
                        if result.get('error'):raise RuntimeError('Infrastructure failure: collection remains incomplete')
                        if result['resolved']:good.append(str(episode));entry['samples']+=operator.samples(row,episode)
                        else:bad.append(str(episode));entry['failures'].append([row,str(episode)])
                    if state['reflector'] is None:
                        for failure in bad:
                            for success in good:state['reflector_pool']+=operator.samples(row,success,role='reflector',failed_episode=failure)
                # Bootstrap with OLD reflector until the one-per-round training qualifies.
                if state['reflector'] is None:
                    for index,(row,bad) in enumerate(entry['failures']):
                        episode=where/'bootstrap'/str(index)
                        result=services.rerest_execute(row,reflector,episode,failed_episode=bad,seed=seed+10000+index,temperature=operator.temperature)
                        if result.get('error'):raise RuntimeError('Unresolved reflector bootstrap infrastructure error')
                        if result['resolved']:state['reflector_pool']+=operator.samples(row,episode,role='reflector',failed_episode=bad)
                entry['complete']=True
            persist()
        if method=='rerest' and state['reflector'] is None:
            unique={content_id(s):s for s in state['reflector_pool']};state['reflector_pool']=list(unique.values())
            cfg,_=operator.training_config(c,operator.settings['reflector'],role='reflector')
            ready=readiness(state['reflector_pool'],set(),dict(qualification=cfg['qualification'],data_training=cfg['data_training'],validation_groups=sorted(held)))
            if ready['ready']:
                pool=root/'reflector-data/pool.jsonl';save(pool,state['reflector_pool']);write_json(pool.parent/'progress.json',{'initial_ids':[]})
                reflector,info=invoke_training(c,operator.settings['reflector'],root/'reflector-training',lambda: services.rerest_train(reflector,pool,root/'reflector-training',role='reflector',settings=operator.settings['reflector']),kind='data_reflector')
                state.update(reflector=reflector,reflector_training=info);persist()
                operator._state['reflector']=dict(state=reflector,pool=str(pool),pool_sha256=file_sha256(pool))
        if method=='rerest' and state['reflector'] is not None:
            for index in range(batch+1):
                e=state['batches'][str(index)]
                if e.get('repaired'):continue
                for failure_index,(row,bad) in enumerate(e['failures']):
                    episode=root/f'batch-{index:06d}'/'trained-reflector'/str(failure_index)
                    result=services.rerest_execute(row,state['reflector'],episode,failed_episode=bad,seed=42+c.iteration*100000+index*1000+failure_index,temperature=operator.temperature)
                    if result.get('error'):raise RuntimeError('Unresolved trained-reflector infrastructure error')
                    if result['resolved']:e['samples']+=operator.samples(row,episode)
                e['repaired']=True;persist()
                if str(index) not in collector.doc['batches']:
                    collector.batch(index,dict(seed=42,round=c.iteration,batch=index),e['samples'],dict(directory=str(root/f'batch-{index:06d}')))
            collector.reflector(trained=True,repair_complete=True,checkpoint_receipt=dict(adapter_path=state['reflector'].get('adapter_path')))
        elif method=='toolgrad':
            collector.batch(batch,dict(seed=42,round=c.iteration,batch=batch),entry['samples'],dict(directory=str(where)))
        # Re-ReST direct successes are deliberately not a stopping condition
        # until trained-reflector repair has finished for every collected batch.
        if collector.ready():break
        batch+=1
    selected=collector.seal();new=[r['sample'] for r in selected]
    # Keep validation supervision separate in the pool; never count it as quota.
    validation={content_id(s):s for e in state['batches'].values() for s in e['samples'] if s['split_group'] in held and services.operator_v1_verify_sample(s)}
    unique={content_id(s):s for s in old+new+list(validation.values())}
    pool=root/'student-data/pool.jsonl';save(pool,list(unique.values()));write_json(pool.parent/'progress.json',{'initial_ids':[s['sample_id'] for s in old]})
    write_json(root/'new-training-manifest.json',{'content_ids':[r['sample_id'] for r in selected],
        'native_ids':[s['sample_id'] for s in new],'parent_native_ids':[s['sample_id'] for s in old],
        'count':128,'pool_sha256':file_sha256(pool),'validation_groups':sorted(held)})
    settings={**(operator.settings['student'] if method=='rerest' else operator.training),**DATA_RECIPE}
    def train_target():
        if method=='rerest':return services.rerest_train(c.state,pool,root/'student-training',role='student',settings=settings)
        return services.toolgrad_train(c.state,pool,root/'student-training',settings=settings)
    candidate,info=invoke_training(c,settings,root/'student-training',train_target,kind='data_student',new_ids=[s['sample_id'] for s in new])
    candidate.update(data_path=str(pool),data_version=c.state.get('data_version',0)+1)
    return OperatorResult(candidate,dict(protocol='operator-v1',new_effective_samples=128,batches=batch+1,training=info,manifest=str(root/'new-training-manifest.json')))

def bind(operator,c,services):
    """Bind the same encode_example used by the actual native SFT trainer."""
    from modeling.train import encode_example
    from transformers import AutoTokenizer
    from common import file_sha256
    model=Path(c.config['student']['path'])
    tokenizer=AutoTokenizer.from_pretrained(model,local_files_only=True)
    tokfiles={p.name:file_sha256(p) for p in model.iterdir() if p.name.startswith(('tokenizer','special_tokens','chat_template')) and p.is_file()}
    tokenizer_id=digest(tokfiles)
    def encode(sample):
        try:
            row=encode_example(tokenizer,sample,16384)
        except ValueError:
            return dict(tokenizer_sha256=tokenizer_id,input_tokens=16385,target_tokens=0,completion_only=True)
        target=sum(v!=-100 for v in row['labels'])
        return dict(tokenizer_sha256=tokenizer_id,input_tokens=len(row['input_ids'])-target,target_tokens=target,completion_only=True)
    def verify(sample):
        operator.validate_pool([sample],c.improve_rows)
        return True
    services.operator_v1_encode=encode;services.operator_v1_verify_sample=verify
