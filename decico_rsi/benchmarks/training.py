"""Explicit gold-supervised static samples, not fabricated successful executions."""
from collections import Counter
import json
from common import digest, public_task
from benchmarks.scoring import canonical_answer
from benchmarks.runtime import prompt


def source_of(sample):
    domain=sample['task']['domain']
    if domain != 'bfcl':
        raise ValueError('Only BFCL training samples are supported')
    return domain


def sample(row):
    from benchmarks.bfcl_multiturn import is_multiturn
    if is_multiturn(row):raise ValueError('Use step-aligned multi-turn replay_samples, not static supervision')
    if row['split_role']!='improve':raise ValueError('Only improve examples can become SFT data')
    messages=prompt(row)
    target={'role':'assistant','content':json.dumps(canonical_answer(row),ensure_ascii=False)}
    return {'task':public_task(row),'split_group':row['split_group'],'split_role':'improve',
            'messages':messages,'target':target,'tools':None,'failure_labels':[],
            'sample_id':digest(['static-supervision-v1',row['domain'],row['task_id'],messages,target]),
            'verification':{'resolved':True,'kind':'gold_static_match','alignment_version':'static-v1',
                            'benchmark_score_claim':False,'content_identity':row['content_identity']}}


def additions(rows,existing,limit):
    if type(limit) is not int or limit<1:raise ValueError('Static admission limit must be positive')
    known={s['sample_id'] for s in existing};result=[]
    for source in ('bfcl',):
        candidates=sorted((r for r in rows if r['domain']==source),key=lambda r:digest(['curriculum',r['task_id']]))
        count=0
        for row in candidates:
            s=sample(row)
            if s['sample_id'] in known:continue
            result.append(s);count+=1
            if count>=limit:break
    return result


def balanced_weights(samples,weights,priorities=(),factor=2.0):
    sources=[('bfcl/' + s['category']) if s.get('category') and ('bfcl/' + s['category']) in weights
             else s['task']['domain'] if s['task']['domain'] in weights else source_of(s) for s in samples]
    if any(k.startswith('bfcl/') for k in weights) and set(sources) != set(weights):
        raise ValueError('Every BFCL training category needs actual encoded coverage')
    if set(sources)-set(weights):raise ValueError('Training source missing a configured weight')
    if any(type(v) not in (int,float) or not 0<v<=1 for v in weights.values()):raise ValueError('Invalid source weights')
    factors=[factor if set(priorities)&set(s.get('failure_labels') or []) else 1.0 for s in samples]
    totals={source:sum(f for s,f in zip(sources,factors) if s==source) for source in set(sources)}
    # Renormalize priorities WITHIN a source; they must not change its total mass.
    return [weights[source]*f/totals[source] for source,f in zip(sources,factors)]
