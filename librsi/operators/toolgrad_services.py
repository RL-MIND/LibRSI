"""Production ToolGrad services; source generation is independent of Improve."""
import copy
import random
from pathlib import Path


def generate(services, directory, *, catalog_path, catalog_sha256, settings, seed):
    from common import write_json
    from .toolgrad_backend import ToolBenchBackend, load_catalog, rank_distractors
    from .toolgrad_core import generate as build_workflow
    from .toolgrad_samples import compile_bundle
    directory = Path(directory)
    source = load_catalog(catalog_path, catalog_sha256)
    catalog = source['tools']
    if len(catalog) < settings['candidate_tools']:
        raise ValueError('ToolGrad catalog has fewer APIs than candidate_tools')
    write_json(directory / 'catalog.json', source)
    backend = ToolBenchBackend(**{k: settings[k] for k in ('endpoint', 'timeout', 'temperature')})
    n = settings['workflows']
    negative_indices = set(random.Random(seed).sample(range(n), int(n * settings['negative_ratio'])))
    samples = []
    summary = {'requested_workflows': n, 'successful_workflows': 0, 'compiled_workflows': 0,
               'execution_attempts': 0, 'successful_api_calls': 0, 'selected_api_calls': 0,
               'api_calls': 0, 'negative_samples': 0, 'catalog_sha256': catalog_sha256,
               'settings': settings, 'generation_seed': seed,
               'source': source.get('provenance', {}),
               'serialization': 'librsi_json_name_arguments'}
    # The embedding matrix is computed once per invocation, entirely on CPU.
    embedding_cache = {}
    if settings['distractors'] == 'embedding':
        # Check/download the CPU retriever before spending any Teacher calls.
        rank_distractors(catalog, [catalog[0]['schema']['function']['name']],
            mode='embedding', seed=seed, embedding_model=settings['embedding_model'],
            embedding_revision=settings['embedding_revision'], cache=embedding_cache)
    for index in range(n):
        where = directory / 'workflows' / str(index)
        generated = build_workflow(catalog, backend, where, seed=seed + index,
            **{k: settings[k] for k in ('steps', 'batch_size', 'num_proposals', 'max_attempts', 'workers')})
        steps = [s for chain in generated['workflow']['chains'].values() for s in chain]
        reports = [r for event in generated['trace'] for r in event.get('reports', [])]
        summary['execution_attempts'] += sum(len(r['attempts']) for r in reports)
        summary['api_calls'] += sum('receipt' in a for r in reports for a in r['attempts'])
        summary['successful_api_calls'] += sum(r['success'] for r in reports)
        summary['selected_api_calls'] += len(steps)
        if steps:
            summary['successful_workflows'] += 1
            positive = list(dict.fromkeys(s['name'] for s in steps))
            ranked = rank_distractors(catalog, positive, mode=settings['distractors'], seed=seed + index,
                embedding_model=settings['embedding_model'], embedding_revision=settings['embedding_revision'],
                cache=embedding_cache)
            compiled = compile_bundle(generated, catalog, ranked, where, seed=seed + index,
                candidate_tools=settings['candidate_tools'], include_negative=index in negative_indices,
                catalog_path=directory / 'catalog.json',
                metadata={'catalog_sha256': catalog_sha256, 'source': source.get('provenance', {}),
                          'settings': settings})
            summary['compiled_workflows'] += bool(compiled)
            summary['negative_samples'] += sum(s['verification']['negative'] for s in compiled)
            samples.extend(compiled)
        summary.update(backend.totals())
        write_json(directory / 'progress.json', {**summary, 'completed_workflows': index + 1})
    summary['generation_pass_rate'] = summary['successful_workflows'] / n
    summary['generated_samples'] = len(samples)
    write_json(directory / 'summary.json', summary)
    return samples, summary


def training_config(context, settings, samples):
    cfg = copy.deepcopy(context.config)
    domains = sorted({s['task']['domain'] for s in samples})
    cfg['training'].update(initialization='latest_accepted',
                           source_weights={d: 1 / len(domains) for d in domains} if domains else {})
    recipe = {k: settings[k] for k in ('epochs', 'learning_rate', 'effective_batch_size')}
    recipe['data_mixture'] = 'uniform'
    cfg['qualification'] = {'min_samples': settings['min_samples'], 'min_tasks': settings['min_tasks'],
                            'min_domains': 1, 'min_failure_types': 0}
    cfg['data_training']['min_new_verified_train_samples'] = 1
    return cfg, recipe


def train(services, state, data_path, directory, *, settings):
    from common import read_jsonl, write_json
    from learning.trajectories import validate_pool
    from operators.model_rsi import run
    samples = read_jsonl(data_path)
    validate_pool(samples, services.context.improve_rows)
    cfg, recipe = training_config(services.context, settings, samples)
    write_json(Path(directory) / 'toolgrad-training.json', {
        'method': 'ToolGrad', 'recipe': recipe, 'initialization': 'latest_accepted',
        'parent_model': state['model'], 'source_weights': cfg['training']['source_weights'],
        'supervision': 'executed ToolGrad workflows',
        'data_profiles': sorted({s.get('verification', {}).get('alignment_version', 'unknown') for s in samples}),
        'serialization': 'librsi_json_name_arguments', 'qualification': cfg['qualification']})
    return run({**state, 'recipe': recipe}, str(data_path), cfg, directory,
        services.context.iteration, [], model_policy={'recipe_space': {k: [v] for k, v in recipe.items()}},
        qualification=cfg['qualification'], training_role='data', supervision_role='toolgrad_student')
