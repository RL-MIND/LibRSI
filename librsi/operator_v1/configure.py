"""Materialize one local report config from immutable inputs. No model calls."""
import argparse
import os
import hashlib
import json
import sys
from pathlib import Path
from .plan import MODELS, SEEDS
from .protocol import INITIAL_RECIPE, DATA_RECIPE, METHODS, COUNTS, SPACE, common_holdout
from .release import require, splits

def source_hash(root):
    files = [*root.glob('*.py')]
    for package in ('decico_rsi','librsi'):
        files.extend((root/package).rglob('*.py'))
    files.append(root/'librsi/operator_v1/presets.json')
    h = hashlib.sha256()
    for path in sorted(files):
        h.update(path.relative_to(root).as_posix().encode())
        h.update(hashlib.sha256(path.read_bytes()).digest())
    return h.hexdigest()

def build(*,root,model_dir,model,benchmark,method,seed,partitions,data_root,run_dir,
          env_python,train_python,gpu,proxy_port,upstream_port,pool=None):
    b = benchmark
    require(model in MODELS and seed in SEEDS,'Model or seed')
    require(proxy_port!=upstream_port,'The proxy and serving ports must differ')
    kind = METHODS[method]
    hp = kind=='hp'
    presets = json.loads(Path(__file__).with_name('presets.json').read_text())[b]
    files = {k:str(partitions/f'{k}.jsonl') for k in ('improve','selection','audit')}
    rows = {k:[json.loads(l) for l in Path(v).read_text().splitlines() if l.strip()]
            for k,v in files.items()}
    splits(rows)
    require(tuple(map(len,rows.values()))==COUNTS[b], 'Wrong split size')
    panel = common_holdout(rows['improve'])
    q = dict(min_samples=64 if hp else 8,min_tasks=16 if hp else 2,
             min_domains=1,min_failure_types=int(hp))
    index = model_dir/'model.safetensors.index.json'
    cfg = dict(protocol='operator-v1',run_id=f'{b}-{model}-{method}-{seed}',rounds=6,
        model_training_seed=seed, seed=seed, benchmark=b, method=method,
        operator=presets[method], operators=[{'hp':'model','data':'data','harness':'harness'}[kind]],
        student=dict(name=model,path=str(model_dir)), inference_mode='student_only',
        weight_manifest_sha256=hashlib.sha256(index.read_bytes()).hexdigest(),
        source_sha256=source_hash(root), student_service_ownership='external',
        serving_requirements=dict(student=dict(model=model,max_model_len=131072)),
        serving_backend=dict(version=1,vllm_version='0.17.1',student_gdn_prefill='fla',
            teacher_gdn_prefill='fla',receipt_dirs={'student':str(run_dir/'serving-receipts')}),
        gpu=str(gpu),upstream_port=upstream_port,proxy_port=proxy_port,
        api_base=f'http://127.0.0.1:{proxy_port}/v1',request_ledger=str(run_dir/'ledger'),
        env_python=str(env_python), train_python=str(train_python),data_root=str(data_root),
        data=str(partitions),partitions=files,execution=presets['execution'],
        max_proposal_calls=1024, parallel_evaluation={'workers':8},
        backend=dict(max_length=16384,max_new_tokens=256,training_timeout=21600,
             gpu_min_free_mb=60000,gpu_reserve_mb=8192,load_timeout=600),
        training=dict(INITIAL_RECIPE if hp else DATA_RECIPE,max_length=16384,
                      gpu=gpu,initialization='latest_accepted'),
        data_training=dict(min_new_verified_train_samples=128 if kind=='data' else 0),
        qualification=q,qualification_settings=q,recipe_space=SPACE,
        teacher=None,user_simulator=None,data_service=None,
        learning_readiness_receipt=str(run_dir/'readiness.json'),
        harness_readiness_receipt=str(run_dir/'readiness.json'))
    names = dict(rerest='rerest_data', toolgrad='toolgrad_data',llambo='llambo_model',
                 dynmeanbo='librsi.operators.dynmeanbo:DynMeanBOModel',
                 gepa='gepa_harness',metaharness='metarsi_harness',ace='ace_harness',
                 reasoningbank='librsi.operators.reasoningbank:ReasoningBankHarness')
    cfg['librsi']={'operators':{cfg['operators'][0]:dict(name=names[method],params=cfg['operator'])}}
    if hp:
        cfg.update(hp_public_pool=str(pool or run_dir/'pool.jsonl'),
                   _operator_v1_hp_panel=panel,
                   _operator_v1_validation_groups=sorted({r['split_group'] for r in panel}))
    return cfg

def main():
    os.umask(0o077)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',choices=MODELS,required=True)
    parser.add_argument('--benchmark',choices=COUNTS,required=True)
    parser.add_argument('--method',choices=METHODS,required=True)
    parser.add_argument('--seed',type=int,choices=SEEDS,required=True)
    for k in ('model-dir','partitions','data-root','run-dir','env-python','train-python','pool'):
        # Keep the venv interpreter path even when it points to a symlink.
        convert = Path.absolute if k.endswith('-python') else Path.resolve
        parser.add_argument('--'+k, type=lambda p, fn=convert: fn(Path(p)), required=k!='pool')
    for k,n in [('gpu',0),('proxy-port',8001),('upstream-port',8000)]:
        parser.add_argument('--'+k,type=int,default=n)
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[2]
    require((root/'q4_learning_runner.py').is_file(),'Run from the source distribution')
    cfg=build(root=root,**vars(args))
    args.run_dir.mkdir(exist_ok=True,parents=True)
    with (args.run_dir/'config.json').open('x') as f:
        json.dump(cfg,f,indent=2)
    print(cfg['run_id'])

if __name__=='__main__':
    main()
