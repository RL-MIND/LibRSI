"""Checks shared by the v1 runners. These checks do not make model calls."""
from .plan import MODELS, SEEDS, POOL
from .protocol import METHODS, COUNTS, common_holdout, SPACE, DATA_RECIPE
import json
from pathlib import Path

def require(ok, message):
    if not ok:
        raise ValueError(message)

def splits(rows):
    seen, groups = set(), set()
    for role in ('improve', 'selection', 'audit'):
        ids = [str(r['task_id']) for r in rows[role]]
        current = {r['split_group'] for r in rows[role] if r.get('split_group') is not None}
        require(ids and len(set(ids)) == len(ids) and not seen.intersection(ids),
                f'Empty, duplicate or overlapping task IDs in {role}')
        require(not groups.intersection(current), f'Overlapping split groups in {role}')
        seen.update(ids)
        groups.update(current)

def validate_run(cfg, rows):
    splits(rows)
    b, method = cfg['benchmark'], cfg['method']
    require(cfg['protocol']=='operator-v1' and cfg['rounds']==6, 'Wrong protocol or rounds')
    require(cfg['seed'] in SEEDS and cfg['student']['name'] in MODELS, 'Unknown report setting')
    require(tuple(len(rows[k]) for k in ('improve','selection','audit'))==COUNTS[b], 'Partition size')
    require(not cfg.get('teacher') and cfg.get('inference_mode')=='student_only','Student only')
    if b!='bfcl':
        require(cfg['execution']['temperature']==0 and cfg['execution']['max_steps']==50,'Decoding')
    kind = METHODS[method]
    op = cfg['operator']
    if kind=='harness':
        require(op['max_metric_calls']==256, 'Harness execution cap')
        return
    require(cfg['training']['max_length']==16384,'Training length')
    if kind=='data':
        require(cfg['data_training']['min_new_verified_train_samples']==128,'Data budget')
        require(all(cfg['training'][k]==v for k,v in DATA_RECIPE.items()),'Training recipe')
        return
    require(op['max_trainings' if method=='llambo' else 'trials']==6,'HP cap')
    require(cfg['recipe_space']==SPACE, 'Recipe space')
    panel = common_holdout(rows['improve'])
    require(panel==cfg['_operator_v1_hp_panel'],'Unexpected internal evaluation panel')
    held = {r['split_group'] for r in panel}
    require(held==set(cfg['_operator_v1_validation_groups']),'Internal holdout mismatch')
    samples = [json.loads(l) for l in Path(cfg['hp_public_pool']).read_text().splitlines() if l.strip()]
    require(sum(s['split_group'] not in held for s in samples)==POOL[b], 'Gradient pool size')
