"""Versioned improve rotation and least-served correction scheduling.

Only prior data-preparation journals are read. No selection/audit data is used.
A completed parent visit counts once, whether it produced a sample or not.
"""
from collections import Counter
from pathlib import Path
from common import digest, read_json, write_json, file_sha256, is_validation_group
from infra import InspectionRequired
from controller.improve_sampling import sample

POLICY = 'bfcl-rotation300-least-corrected-v1'

def amendment(root, iteration):
    path = Path(root)/'learning-schedule-amendment.json'
    if not path.exists():
        return None
    spec = read_json(path)
    if (spec.get('policy') != POLICY or type(spec.get('effective_from_iteration')) is not int
            or spec['effective_from_iteration'] < 1 or spec.get('improve_tasks') != 300
            or spec.get('correction_count_unit') != 'completed_parent_visit_in_prior_preparations'):
        raise InspectionRequired('Invalid learning schedule amendment')
    if iteration < spec['effective_from_iteration']:
        return None
    return dict(policy=POLICY, effective_from_iteration=spec['effective_from_iteration'],
                amendment_sha256=file_sha256(path), improve_tasks=300,
                correction_count_unit=spec['correction_count_unit'])

def sample_for_run(rows, iteration, bfcl_count, seed, *, run_root, step):
    spec = amendment(run_root, iteration)
    if spec is None:
        chosen, receipt = sample(rows, iteration, bfcl_count, seed)
    else:
        if Path(step).resolve() != (Path(run_root)/'iterations'/f'{iteration:03d}').resolve():
            raise InspectionRequired('Sampling iteration path mismatch')
        # The preceding full-pool round traversed each category entirely.
        # The new 300-task schedule starts at offset zero and advances each round.
        offset = iteration-spec['effective_from_iteration']
        chosen, receipt = sample(rows, offset, spec['improve_tasks'], seed)
        receipt.update(iteration=iteration, rotation_round=offset, learning_schedule=spec,
                       base_config_bfcl_tasks=bfcl_count)
    path = Path(step)/'improve-sampling.json'
    if path.exists() and read_json(path) != receipt:
        raise InspectionRequired('Cannot reinterpret an existing improve sample')
    return chosen, receipt

def history_counts(root, iteration, seed):
    root=Path(root); counts=Counter(); evidence={}
    for folder in sorted((root/'data-preparation').glob('*')):
        if not folder.is_dir() or not folder.name.isdigit() or int(folder.name)>=iteration:
            continue
        progress=folder/'progress.json'
        if not progress.exists():
            continue
        doc=read_json(progress); done=doc.get('correction_completed',[])
        if not isinstance(done,list) or any(not isinstance(t,str) for t in done) or len(done)!=len(set(done)):
            raise InspectionRequired('Malformed historical correction completion journal')
        evidence[str(progress.relative_to(root))]=file_sha256(progress)
        for task_id in done:
            directory=folder/'correction'/digest([seed,task_id])[:20]
            contract=directory/'contract.json'
            results=sorted(directory.glob('attempt-*/result.json'))
            if not contract.is_file() or not results or read_json(contract).get('parent',{}).get('task_id')!=task_id:
                raise InspectionRequired('Historical correction lacks committed evidence')
            evidence[str(contract.relative_to(root))]=file_sha256(contract)
            for result in results:
                evidence[str(result.relative_to(root))]=file_sha256(result)
            counts[task_id]+=1
    return counts,evidence

def correction_order(parents, run_root, output, seed):
    root,output=Path(run_root),Path(output)
    receipt=output/'correction-priority.json'
    iteration=int(output.name) if output.name.isdigit() else -1
    spec=amendment(root,iteration)
    if spec is None:
        if receipt.exists():
            raise InspectionRequired('Cannot remove a bound correction priority policy')
        return parents
    if output.resolve()!=(root/'data-preparation'/f'{iteration:03d}').resolve():
        raise InspectionRequired('Correction priority iteration path mismatch')
    counts,evidence=history_counts(root,iteration,seed)
    keys=[str(p['task_id']) for p in parents]
    if len(keys)!=len(set(keys)):
        raise InspectionRequired('Duplicate correction parent')
    ordered=[]
    for count in sorted({counts[k] for k in keys}):
        buckets={}
        for parent in parents:
            if counts[str(parent['task_id'])]==count:
                buckets.setdefault((parent['category'],is_validation_group(parent['split_group'])),[]).append(parent)
        names=sorted(buckets)
        if names:
            shift=(iteration-spec['effective_from_iteration'])%len(names)
            names=names[shift:]+names[:shift]
        for bucket in buckets.values():
            bucket.sort(key=lambda p:digest([seed,iteration,str(p['task_id'])]))
        for index in range(max((len(b) for b in buckets.values()),default=0)):
            for name in names:
                if index<len(buckets[name]):ordered.append(buckets[name][index])
    bound=dict(learning_schedule=spec,iteration=iteration,seed=seed,
               input_parent_ids_sha256=digest(keys),prior_completion_counts={k:counts[k] for k in sorted(keys)},
               prior_evidence_sha256=evidence,ordered_task_ids=[str(p['task_id']) for p in ordered],
               tie_break='category/split-side interleave, category rotation, seed+iteration task order',
               current_preparation_excluded_from_counts=True)
    if receipt.exists():
        if read_json(receipt)!=bound:
            raise InspectionRequired('Correction priority inputs changed during preparation')
    elif list((output/'correction').glob('*/contract.json')):
        raise InspectionRequired('Cannot change priority after corrections have started')
    else:
        write_json(receipt,bound)
    return ordered
