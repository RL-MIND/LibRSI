"""Recompute rule promotion stability from paired per-task measurements."""
from collections import defaultdict
from benchmarks.robust_gate import source, assess, repeat_count


def weighted_score(rows, vector, weights):
    groups=defaultdict(lambda:defaultdict(list))
    for row in rows:
        groups[source(row, weights)][row.get('split_group',row['task_id'])].append(vector[(row['domain'],str(row['task_id']))])
    if set(groups)!=set(weights):raise ValueError('Missing benchmark in meta evaluation')
    return sum(weights[s]*sum(sum(v)/len(v) for v in g.values())/len(g) for s,g in groups.items())


def judge(replicas, rows, config, seeds):
    repeats = repeat_count(config, 'meta_evaluation_repeats')
    differences=[0.0]*len(rows)
    if len(replicas)!=len(seeds) or not rows:raise ValueError('Meta task evidence missing')
    for replica,seed in zip(replicas,seeds):
        if replica['seed']!=seed or len(replica['task_measurements'])!=repeats:raise ValueError('Meta repeat evidence incomplete')
        for i,repeat in enumerate(replica['task_measurements']):
            if len(repeat)!=len(rows):raise ValueError('Meta task coverage incomplete')
            for j,values in enumerate(repeat):
                if set(values)!={'initial','old','new'} or any(type(v) is not bool for v in values.values()):
                    raise ValueError('Invalid meta task outcome')
                differences[j]+=(int(values['new'])-int(values['old']))/(repeats*len(replicas))
            for arm in ('initial','old','new'):
                vector={(r['domain'],str(r['task_id'])):v[arm] for r,v in zip(rows,repeat)}
                if weighted_score(rows,vector,config['robust_gate']['source_weights'])!=replica['measurements'][i][arm]:
                    raise ValueError('Meta aggregate contradicts task measurements')
    return assess(rows,differences,config['robust_gate'],config['seed'],config['robust_gate']['minimum_meta_groups'])
