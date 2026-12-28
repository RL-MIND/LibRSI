"""Portable report protocol. Printing the matrix launches no experiments."""
import json
from .protocol import METHODS, COUNTS, SPACE, DATA_RECIPE

MODELS = ('Qwen3-4B', 'Qwen3.5-35B-A3B')
SEEDS = (42, 2026)
POOL = dict(bfcl=64, alfworld=64, webshop=178)
BUDGET = dict(data=128, hp=6, harness=256)

def plans():
    for model in MODELS:
        for bench, counts in COUNTS.items():
            for method, kind in METHODS.items():
                for seed in SEEDS:
                    run = dict(run_id=f'{bench}-{model}-{method}-{seed}', protocol='operator-v1',
                               benchmark=bench, model=model, method=method, kind=kind,
                               seed=seed, rounds=6, schedule=[method]*6,
                               partitions=dict(zip(('improve','selection','audit'),counts)),
                               budget=BUDGET[kind], validation='wins > losses', temperature=0.0,
                               max_steps=1 if bench=='bfcl' else 50)
                    if kind=='data':
                        run.update(recipe=DATA_RECIPE, sampling_temperature=0.7)
                    elif kind=='hp':
                        run.update(pool_size=POOL[bench], internal_panel=32, space=SPACE)
                    yield run

def main():
    for row in plans():
        print(json.dumps(row, sort_keys=True))

if __name__ == '__main__':
    main()
