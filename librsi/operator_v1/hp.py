from numbers import Real
"""Four-dimensional HP-only entry, independent of historical Data/Model alternation."""
import math
from .protocol import SPACE,INITIAL_RECIPE

KEYS=tuple(SPACE)

def normalize(recipe):
    if not isinstance(recipe,dict) or set(recipe)!=set(KEYS):raise ValueError('Complete four-dimensional recipe required')
    out={}
    for key,spec in SPACE.items():
        val=recipe[key]
        if type(val) not in (int,float) or not math.isfinite(val):raise ValueError('Nonfinite recipe')
        if isinstance(spec,list):
            if type(val) is not int or val not in spec:raise ValueError('Invalid discrete batch')
        elif spec['type']=='int':
            if type(val) is not int or not spec['min']<=val<=spec['max']:raise ValueError('Invalid epochs')
        else:
            val=float(format(val,'.3g'))
            if not spec['min']<=val<=spec['max']:raise ValueError('Out-of-range recipe')
        out[key]=val
    return out

def validate_candidate(recipe,parent,history=()):
    recipe,parent=normalize(recipe),normalize(parent)
    if not 1<=sum(recipe[k]!=parent[k] for k in KEYS)<=4:raise ValueError('Change 1 to 4 dimensions')
    if recipe in [normalize(r) for r in history]:raise ValueError('Duplicate effective recipe')
    return recipe

class RecipeCodec:
    keys=KEYS
    def __init__(self,reference=None,space=None):
        if space is not None and space!=SPACE:raise ValueError('Shared space required')
        self.reference=normalize({k:(reference or INITIAL_RECIPE)[k] for k in KEYS});self.space=SPACE
    def encode(self,recipe):
        r=normalize(recipe)
        return [math.log(r['learning_rate']/1e-5)/math.log(5),
                [4,8,16].index(r['effective_batch_size'])/2,
                (r['epochs']-1)/2,(r['failure_weight']-1)/2]
    def decode(self,x):
        if len(x)!=4 or any(not isinstance(v,Real) or isinstance(v,bool) or not math.isfinite(v) or not 0<=v<=1 for v in x):raise ValueError('Four coordinates in [0,1] required')
        x=[float(v) for v in x]
        # Deterministic lower tie-break at ordinal boundaries.
        ordinal=lambda v:min(range(3),key=lambda i:(abs(v-i/2),i))
        return normalize(dict(learning_rate=1e-5*5**x[0],effective_batch_size=[4,8,16][ordinal(x[1])],
                              epochs=1+ordinal(x[2]),failure_weight=1+2*x[3]))

def macro_score(results,rows):
    from .protocol import summarize
    report=summarize(results,rows,rows[0]['domain'])
    return sum(v['accuracy'] for v in report['categories'].values())/len(report['categories'])

def validate_pool(samples,panel,native_qualification):
    groups={r['split_group'] for r in panel}
    if len(panel)!=32 or len(groups)!=32:raise ValueError('Shared 32-group panel required')
    if len(samples)<64 or len({s['task_id'] if 'task_id' in s else s['task']['task_id'] for s in samples})<16:raise ValueError('Public pool requires 64 samples / 16 tasks')
    if any(s['split_group'] in groups for s in samples):raise ValueError('Pool leaks held-out groups')
    if not any(s.get('failure_labels') or s.get('failure_type') for s in samples):raise ValueError('One evidenced failure label required')
    if not native_qualification(samples):raise ValueError('Native trainer rejected shared pool')
