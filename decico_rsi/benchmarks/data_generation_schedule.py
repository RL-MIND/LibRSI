"""Explicit Data-only ordering of the same remaining parent/visit actions."""
from collections import defaultdict
from common import is_validation_group

def order(parents,samples,settings):
    from modeling.generation_failure import policy
    spec=(policy() or {}).get('data_generation_scheduling')
    if not spec:return parents
    if spec.get('version')!='coverage-priority-v1':raise ValueError('Unknown Data generation schedule')
    counts=defaultdict(int);groups=defaultdict(set)
    for sample in samples:
        cat=sample['category'];counts[cat]+=1;groups[cat].add(sample['split_group'])
    def score(parent):
        cat=parent['category'];g=parent['split_group'];side=is_validation_group(g)
        sides={is_validation_group(v) for v in groups[cat]}
        return (side not in sides,
                len(groups[cat])<settings['minimum_groups_per_category'] and g not in groups[cat],
                counts[cat]<settings['minimum_samples_per_category'])
    # Stable ties retain the original deterministic parent order.
    return sorted(parents,key=score,reverse=True)

def actions(parents,sample_view,settings,completed):
    """Choose across remaining visits; identifiers/prompts/seeds are unchanged."""
    from common import digest
    from modeling.generation_failure import policy
    spec=(policy() or {}).get('data_generation_scheduling')
    remaining=[(visit,p) for visit in range(settings['tasks_per_parent']) for p in parents
               if digest([p['task_id'],visit]) not in completed]
    if not spec:
        yield from remaining
        return
    if spec.get('version')!='coverage-priority-v1':raise ValueError('Unknown Data generation schedule')
    while remaining:
        samples=sample_view();counts=defaultdict(int);groups=defaultdict(set)
        for sample in samples:counts[sample['category']]+=1;groups[sample['category']].add(sample['split_group'])
        def score(action):
            visit,parent=action;cat=parent['category'];g=parent['split_group']
            return (is_validation_group(g) not in {is_validation_group(v) for v in groups[cat]},
                    len(groups[cat])<settings['minimum_groups_per_category'] and g not in groups[cat],
                    counts[cat]<settings['minimum_samples_per_category'])
        index=max(range(len(remaining)),key=lambda i:score(remaining[i]))
        action=remaining.pop(index)
        if digest([action[1]['task_id'],action[0]]) not in completed:yield action
