"""Pure protocol definitions, deterministic membership, and strict paired gates."""
import hashlib
import json
from collections import defaultdict

METHODS = {'rerest':'data','toolgrad':'data','gepa':'harness','metaharness':'harness',
           'ace':'harness','reasoningbank':'harness','llambo':'hp','dynmeanbo':'hp'}
COUNTS = {'bfcl':(437,161,161),'alfworld':(500,180,140),'webshop':(723,176,500)}
SPACE = {'learning_rate':{'type':'log_float','min':1e-5,'max':5e-5,'significant_digits':3},
         'effective_batch_size':[4,8,16], 'epochs':{'type':'int','min':1,'max':3},
         'failure_weight':{'type':'float','min':1.,'max':3.,'significant_digits':3}}
INITIAL_RECIPE = dict(learning_rate=2e-5,effective_batch_size=8,epochs=1,failure_weight=1.)
DATA_RECIPE = dict(learning_rate=1e-4,effective_batch_size=8,epochs=1,failure_weight=1.)
COMPONENTS = ('instructions_extra','workflow_steps','tool_notes','memory.entries')

def digest(value):
    return hashlib.sha256(json.dumps(value,ensure_ascii=False,separators=(',',':'),sort_keys=True).encode()).hexdigest()

def enabled(config):
    return config.get('protocol') == 'operator-v1'

def task_fingerprint(rows):
    ids=sorted(str(r['task_id']) for r in rows)
    if len(ids)!=len(set(ids)): raise ValueError('Duplicate task ID')
    return hashlib.sha256('\n'.join(ids).encode()).hexdigest()

def harness_split(rows, benchmark, method, iteration):
    if method not in METHODS or METHODS[method]!='harness':raise ValueError('Not a Harness method')
    groups=defaultdict(list)
    for row in rows:
        if row.get('split_role')!='improve' or row.get('domain')!=benchmark:raise ValueError('Improve only')
        groups[row['split_group']].append(row)
    if len(groups)<17:raise ValueError('At least 17 independent groups required')
    def key(purpose,identity):return digest([benchmark,42,method,iteration,purpose,identity])
    selected=sorted(groups,key=lambda g:key('validation-group',g))[:16]
    val=[min(groups[g],key=lambda r:key('validation-member',r['task_id'])) for g in selected]
    train=sorted([r for g,rs in groups.items() if g not in selected for r in rs],
                 key=lambda r:key('improve-order',r['task_id']))
    return (train[:100] if method=='metaharness' else train),val

def common_holdout(rows, size=32):
    """Category round-robin; a source group is selected once across categories."""
    groups=defaultdict(list)
    for r in rows:groups[r['split_group']].append(r)
    categories=defaultdict(list)
    for group,rs in groups.items():
        cats={r['category'] for r in rs}
        if len(cats)!=1:raise ValueError('A source group spans categories; resolve before freezing')
        categories[next(iter(cats))].append(group)
    for cat in categories:categories[cat].sort(key=lambda g:digest(['operator-v1',42,g]))
    selected=[];position=0
    while len(selected)<size:
        progress=False
        for cat in sorted(categories):
            if position<len(categories[cat]):selected.append(categories[cat][position]);progress=True
            if len(selected)==size:break
        if not progress:raise ValueError('Insufficient independent holdout groups')
        position+=1
    return [min(groups[g],key=lambda r:str(r['task_id'])) for g in selected]

def strict_pairs(parent, candidate, rows):
    ids=[str(r['task_id']) for r in rows]
    if len(ids)!=len(set(ids)):raise ValueError('Duplicate expected tasks')
    def index(results):
        if len(results)!=len(ids):raise ValueError('Incomplete paired evaluation')
        result={str(r['task_id']):r for r in results}
        if set(result)!=set(ids):raise ValueError('Missing, extra, or duplicate tasks')
        if any(type(r.get('resolved')) is not bool or r.get('error') for r in results):raise ValueError('Unscored/infrastructure outcome')
        return result
    a,b=index(parent),index(candidate)
    cells={k:[] for k in ('wrong_right','right_wrong','right_right','wrong_wrong')}
    for i in ids:
        k=('right' if a[i]['resolved'] else 'wrong')+'_'+('right' if b[i]['resolved'] else 'wrong')
        cells[k].append(i)
    wins,losses=len(cells['wrong_right']),len(cells['right_wrong'])
    denominator=len(cells['right_wrong'])+len(cells['right_right'])
    return dict(accepted=wins>losses,wins=wins,losses=losses,n=len(ids),cells=cells,
                regression_rate=losses/denominator if denominator else None,
                delta_pp=100*(wins-losses)/len(ids))

def summarize(results,rows,benchmark):
    strict_pairs(results,results,rows)
    correct=sum(r['resolved'] for r in results)
    categories={}
    byid={str(r['task_id']):r for r in results}
    for cat in sorted({r['category'] for r in rows}):
        rs=[byid[str(r['task_id'])] for r in rows if r['category']==cat]
        categories[cat]=dict(correct=sum(r['resolved'] for r in rs),n=len(rs),accuracy=sum(r['resolved'] for r in rs)/len(rs))
    out=dict(correct=correct,n=len(rows),accuracy=correct/len(rows),categories=categories)
    if benchmark=='webshop':
        rewards=[r.get('reward',r.get('det_reward')) for r in results]
        out['mean_reward']=sum(rewards)/len(rewards) if all(type(v) in (int,float) for v in rewards) else None
    return out
