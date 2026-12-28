"""Paired task-cluster bootstrap with fixed source weights and regression guards.

Repeated seeds are averaged within tasks, never counted as independent tasks.
Selection is adaptive: intervals are stability diagnostics, not a held-out claim.
"""
import math
import random
from collections import defaultdict, Counter
from common import digest


def repeat_count(config, key, default=3):
    value = config.get(key, default)
    if type(value) is not int or value < 3 or value > 15 or value % 2 != 1:
        raise ValueError(f'{key} must be an odd integer between 3 and 15')
    return value


def source(row, strata=None):
    category = 'bfcl/' + row.get('category', '')
    if row.get('domain') == 'bfcl' and strata is not None and category in strata:
        return category
    if strata is not None and row['domain'] in strata:
        return row['domain']
    raise ValueError('Only BFCL evaluation strata are supported')


def decision_mode(settings):
    mode = settings.get('decision_mode', 'cluster_bootstrap')
    if mode not in ('cluster_bootstrap', 'weighted_mean', 'guarded_mean', 'positive_mean'):
        raise ValueError('Unknown benchmark acceptance decision_mode')
    return mode


def selection_settings(config):
    """Outer candidate policy, separate from meta/final bootstrap diagnostics."""
    settings = dict(config['robust_gate'])
    policy = settings.get('selection_policy', {})
    if not isinstance(policy, dict) or set(policy) - {'minimum_gain'}:
        raise ValueError('Unknown outer selection policy')
    settings.update(minimum_gain=policy.get('minimum_gain', .003),
                    require_positive_bootstrap_lower_bound=False,
                    maximum_source_task_regression={})
    from controller.assistance_protocol import is_v4
    if is_v4(config):
        settings['decision_mode'] = ('positive_mean' if config.get('harness_search', {}).get('version') == 1 else 'guarded_mean')
        settings['online_bootstrap'] = False
    return settings


def assess(rows, differences, settings, seed, minimums):
    mode = decision_mode(settings)
    if len(rows)!=len(differences) or not rows:raise ValueError('Paired coverage missing')
    weights=settings['source_weights']
    if set(minimums) != set(weights):
        raise ValueError('Coverage minimums must match the configured evaluation strata')
    if any(type(v) is not int or v < 1 for v in minimums.values()):
        raise ValueError('Coverage minimums must be positive integers')
    gain = settings.get('minimum_gain')
    if type(gain) not in (int, float) or not math.isfinite(gain) or not 0 <= gain <= 1:
        raise ValueError('Acceptance requires a positive finite gain threshold')
    if any(type(v) not in (int,float) or not math.isfinite(v) or v<=0 for v in weights.values()) or abs(sum(weights.values())-1)>1e-9:
        raise ValueError('Source weights must be positive and sum to one')
    blocks=defaultdict(lambda:defaultdict(list))
    seen=set()
    for row,d in zip(rows,differences):
        key=(row['domain'],str(row['task_id']))
        if key in seen or type(d) not in (int,float) or not math.isfinite(d) or not -1<=d<=1:raise ValueError('Invalid paired difference')
        seen.add(key)
        blocks[source(row, weights)][row.get('split_group',digest(key))].append(d)
    if set(blocks)!=set(weights):raise ValueError('Every configured benchmark must be evaluated')
    means={s:{g:sum(v)/len(v) for g,v in groups.items()} for s,groups in blocks.items()}
    for s,values in means.items():
        if len(values)<minimums[s]:raise ValueError('Insufficient independent task groups for '+s)
    by_source={s:sum(v.values())/len(v) for s,v in means.items()}
    task_deltas = {s: sum(sum(values) for values in groups.values())
                   for s, groups in blocks.items()}
    task_limits = settings.get('maximum_source_task_regression', {})
    require_lower = settings.get('require_positive_bootstrap_lower_bound', True)
    if (type(require_lower) is not bool or not isinstance(task_limits, dict)
            or set(task_limits) - set(weights)
            or any(type(v) is not int or v < 0 for v in task_limits.values())):
        raise ValueError('Invalid bootstrap requirement or source task regression limit')
    effect=sum(weights[s]*by_source[s] for s in weights)
    if mode == 'positive_mean':
        return {'accepted': effect > 1e-12, 'delta': effect,
                'decision_mode': mode, 'acceptance_rule': 'source_balanced_positive_mean',
                'minimum_gain': 0.0, 'by_source': by_source,
                'task_success_deltas': task_deltas, 'bootstrap_computed': False,
                'groups_per_source': {s: len(v) for s,v in means.items()},
                'claim': 'Strict positive paired mean; per-task/source losses are descriptive only'}
    if mode == 'weighted_mean':
        minimum_gain = settings['minimum_gain']
        if (type(minimum_gain) not in (int, float) or not math.isfinite(minimum_gain)
                or not 0 < minimum_gain <= 1):
            raise ValueError('Mean-gain acceptance requires a positive finite threshold')
        return {'accepted': effect >= minimum_gain, 'delta': effect,
                'decision_mode': mode, 'acceptance_rule': 'source_balanced_weighted_mean',
                'minimum_gain': minimum_gain, 'by_source': by_source,
                'groups_per_source': {s: len(v) for s, v in means.items()},
                'method': 'paired task-group repeat means; fixed source weights',
                'claim': 'mean weighted gain only; adaptive selection evidence'}
    if mode == 'guarded_mean':
        regression = settings['maximum_source_regression']
        if type(regression) not in (int, float) or not math.isfinite(regression) or not 0 <= regression <= 1:
            raise ValueError('Invalid source regression limit')
        if require_lower:
            raise ValueError('guarded_mean cannot require a bootstrap lower bound')
        guards = {s: (task_deltas[s] >= -task_limits[s] - 1e-12 if s in task_limits
                      else v >= -regression - 1e-12) for s, v in by_source.items()}
        return {'accepted': effect >= gain - 1e-12 and all(guards.values()),
                'delta': effect, 'decision_mode': mode, 'minimum_gain': gain,
                'by_source': by_source, 'task_success_deltas': task_deltas,
                'source_regression_passed': guards, 'bootstrap_computed': False,
                'groups_per_source': {s: len(v) for s, v in means.items()},
                'claim': 'adaptive paired mean with source regression guards; no significance claim'}
    # Stratify independent sources. Sources sharing a duplicate group are joined
    # so their bootstrap draws preserve cross-source correlation. This avoids
    # empty category strata merely because a public dataset is much larger.
    parents={s:s for s in means}
    def find(s):
        while parents[s]!=s:parents[s]=parents[parents[s]];s=parents[s]
        return s
    owners={}
    for s,values in means.items():
        for g in values:
            if g in owners:parents[find(s)]=find(owners[g])
            else:owners[g]=s
    components=defaultdict(set)
    for s,values in means.items():components[find(s)].update(values)
    strata=[sorted(v) for _,v in sorted(components.items())]
    rng=random.Random(seed)
    comparisons = settings['maximum_comparisons']
    base_alpha, regression = settings['alpha'], settings['maximum_source_regression']
    if (type(comparisons) is not int or comparisons < 1
            or type(base_alpha) not in (int, float) or not 0 < base_alpha < .5
            or type(regression) not in (int, float) or not 0 <= regression <= 1):
        raise ValueError('Invalid bootstrap comparison, alpha or regression budget')
    repeats=settings['bootstrap_replicates'];alpha=base_alpha/comparisons
    if type(repeats) is not int or repeats<100 or not 0<alpha<.5 or repeats*alpha<2:
        raise ValueError('Bootstrap tail needs >=2 draws; increase replicates for this alpha budget')
    draws=[]
    for _ in range(repeats):
        counts=Counter(g for groups in strata for g in rng.choices(groups,k=len(groups)))
        denoms={s:sum(counts[g] for g in values) for s,values in means.items()}
        # Empty stratum is a failed confidence draw, conservatively use -1.
        draws.append(sum(weights[s]*sum(counts[g]*d for g,d in values.items())/denoms[s]
                         for s,values in means.items()) if all(denoms.values()) else -1.0)
    lower=sorted(draws)[max(0,int(alpha*len(draws))-1)]
    # Each task difference is already the mean across paired repeats. A one-task
    # allowance therefore means one mean successful task, not one lost seed vote.
    guards = {s: (task_deltas[s] >= -task_limits[s] - 1e-12 if s in task_limits
                  else v >= -regression - 1e-12) for s, v in by_source.items()}
    accepted=(effect >= gain - 1e-12 and (not require_lower or lower > 0)
              and all(guards.values()))
    return {'accepted':accepted,'delta':effect,'lower_bound':lower,'by_source':by_source,
            'minimum_gain': gain, 'bootstrap_lower_bound_required': require_lower,
            'task_success_deltas': task_deltas, 'source_regression_passed': guards,
            'maximum_source_task_regression': task_limits,
            'maximum_source_rate_regression': {s: regression for s in weights if s not in task_limits},
            'groups_per_source':{s:len(v) for s,v in means.items()},'alpha_per_comparison':alpha,
            'method':'paired task-cluster bootstrap; repeat means; fixed source weights',
            'claim':'adaptive stability diagnostic, not a formal sequential significance guarantee'}


def selection(rows, baseline, candidate, confirmation, config, iteration):
    for summary in (baseline,candidate):
        if summary.get('complete') is not True or any(r.get('error') for r in summary['results']):
            raise ValueError('Execution errors cannot enter robust selection')
    if confirmation.get('scope')!='full' or confirmation.get('reruns',0)<2:
        raise ValueError('Robust selection requires full paired repeats')
    differences=[];n=None
    for row in rows:
        votes=confirmation['tasks'][row['domain']+'|'+str(row['task_id'])]['votes']
        left,right=votes['baseline'],votes['candidate']
        if (len(left)!=len(right) or len(left) != confirmation['reruns'] + 1
                or any(type(v) is not bool for v in left+right)):raise ValueError('Invalid repeated votes')
        if n is not None and n!=len(left):raise ValueError('Unequal repeated coverage')
        n=len(left);differences.append((sum(right)-sum(left))/n)
    settings=selection_settings(config)
    return assess(rows,differences,settings,config['seed']+iteration,settings['minimum_selection_groups'])


def validate_coverage(rows, minimums):
    groups=defaultdict(set)
    for row in rows:groups[source(row, minimums)].add(row.get('split_group',row['task_id']))
    if set(groups)!=set(minimums):raise ValueError('Every configured source needs held-out coverage')
    for name,minimum in minimums.items():
        if type(minimum) is not int or minimum<2 or len(groups[name])<minimum:
            raise ValueError(f'Insufficient {name} held-out groups: {len(groups[name])} < {minimum}')
