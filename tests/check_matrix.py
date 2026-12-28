"""Check native configuration paths without making any API or GPU calls."""
import json, sys, subprocess, tempfile, concurrent.futures
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'decico_rsi')]
from librsi.operator_v1.configure import build
from librsi.operator_v1.plan import plans, POOL
from strategies.model_policy import FAILURE_TYPES

def check(job):
    run = folder/job['run_id']
    run.mkdir()
    b=job['benchmark']
    cfg=build(root=ROOT,model_dir=folder,partitions=folder/b,model=job['model'],
              benchmark=b,method=job['method'],seed=job['seed'],data_root=folder,
              run_dir=run,env_python=sys.executable,train_python=sys.executable,
              gpu=0,proxy_port=9998,upstream_port=9999)
    if job['kind']=='hp':
        held=set(cfg['_operator_v1_validation_groups'])
        train=[x for x in tasks[b] if x['split_group'] not in held][:POOL[b]]
        with (run/'pool.jsonl').open('w') as f:
            for row in train+cfg['_operator_v1_hp_panel'][:8]:
                print(json.dumps(dict(task=row,sample_id=row['task_id'],split_group=row['split_group'],
                    messages=['fixture'],target='fixture',split_role='improve',
                    verification={'resolved':True},failure_labels=[sorted(FAILURE_TYPES)[0]])),file=f)
    (run/'config.json').write_text(json.dumps(cfg))
    runner='q4_harness_runner.py' if job['kind']=='harness' else 'q4_learning_runner.py'
    p=subprocess.run([sys.executable,'-B',runner,'--config',str(run/'config.json'),'--output',
                      str(run/'check'),'--check'],cwd=ROOT,stdout=subprocess.PIPE,
                     stderr=subprocess.STDOUT,text=True)
    if p.returncode or 'CHECK_OK' not in p.stdout:
        print(job['run_id'],p.stdout[-480:],flush=True)
        return False
    return True

if __name__=='__main__':
    jobs=list(plans())
    (ROOT/'.runtime').mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT/'.runtime') as temp:
        folder=Path(temp)
        (folder/'model.safetensors.index.json').write_text('{}')
        tasks={}
        for j in jobs:
            b=j['benchmark']
            if b in tasks:continue
            (folder/b).mkdir()
            for role,n in j['partitions'].items():
                rows=[dict(domain=b,task_id=f'{role}-{i}',category='fixture',
                       split_group=__import__('hashlib').sha256(f'{role}-{i}'.encode()).hexdigest(),split_role=role) for i in range(n)]
                if role=='improve':tasks[b]=rows
                (folder/b/f'{role}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
        if '--quick' in sys.argv:jobs=jobs[:48:2]
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            passed=sum(pool.map(check,jobs))
        print(f'{passed}/{len(jobs)} native static checks passed')
        sys.exit(int(passed!=len(jobs)))
