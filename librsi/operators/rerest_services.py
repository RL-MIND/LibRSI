"""Real BFCL execution and two independent fixed-recipe training branches."""
import copy
from pathlib import Path


def execute(services, row, state, directory, *, seed, temperature, failed_episode=None):
    from common import digest, write_json, read_json
    from modeling import client
    from benchmarks.runtime import run_episode
    from controller.call_meter import phase
    from librsi.operators.rerest_samples import failure_context, reflection_messages
    c = services.context
    if row.get('split_role') != 'improve' or digest(row) not in {digest(r) for r in c.improve_rows}:
        raise ValueError('Re-ReST execution requires unchanged Improve tasks')
    directory = Path(directory)
    failure = failure_context(row, failed_episode) if failed_episode else None
    binding = {
        'row_sha256': digest(row), 'model': state['model'], 'adapter_path': state.get('adapter_path'),
        'seed': seed, 'temperature': temperature,
        'failed_episode': str(Path(failed_episode).resolve()) if failed_episode else None}
    if (directory / 'outcome.json').exists():
        if read_json(directory / 'rerest-binding.json') != binding:
            raise ValueError('Re-ReST cached episode identity changed')
        outcome = read_json(directory / 'outcome.json')
        if outcome.get('error'): raise ValueError('Cannot reuse infrastructure failure')
        return outcome
    client.ensure_served(state['model'], state.get('adapter_path'))
    write_json(directory / 'rerest-binding.json', binding)
    calls = []
    write_json(directory / 'rerest-calls.json', calls)
    def complete(messages, **kwargs):
        actual = reflection_messages(messages, failure) if failure else messages
        with phase('rerest-reflector' if failure else 'rerest-student-sampling'):
            response, usage, sha = client.chat(actual, **kwargs)
        calls.append({'clean_messages': copy.deepcopy(messages), 'messages': actual,
                      'response': response, 'usage': usage, 'request_sha256': sha,
                      'model': kwargs['model'], 'finish_reason': usage.get('finish_reason')})
        write_json(directory / 'rerest-calls.json', calls)
        if usage.get('finish_reason') != 'stop':
            raise client.EpisodeTerminationError('Incomplete Re-ReST generation', 'incomplete_generation')
        return response, usage, sha
    cfg = {**c.config, 'seed': seed, '_temperature': temperature, '_execution_backend': 'student'}
    try:
        from modeling.episode_budget import episode_budget
        with episode_budget(c.config.get('rerest_episode_budget')):
            return run_episode(row, state, cfg, directory, completion=complete)
    except (client.ContextTooLongError, client.EpisodeTerminationError) as exc:
        # A bounded bad sample is not an infrastructure failure. Preserve costs
        # and failed evidence, then let the method continue with other samples.
        from modeling.generation_recovery import CompletionUsage
        accounting = CompletionUsage()
        for call in calls: accounting.add(call['usage'])
        if getattr(exc, 'details', {}).get('trace'): accounting.add(None)
        outcome = {'task_id': row['task_id'], 'domain': 'bfcl', 'split_role': 'improve',
                   'resolved': False, 'det_reward': 0.0, 'episode_dir': str(directory),
                   'execution_model': state['model'], 'seed': seed,
                   'failure_labels': [getattr(exc, 'kind', 'context_overflow')],
                   'termination': {'type': type(exc).__name__, 'message': str(exc),
                                   'details': getattr(exc, 'details', {})},
                   **accounting.summary()}
        write_json(directory / 'outcome.json', outcome)
        return outcome


def training_config(context, settings, *, role):
    cfg = copy.deepcopy(context.config)
    cfg['training'].update(initialization='latest_accepted', source_weights={'bfcl': 1.0})
    # Fixed SFT recipe shared across iterations; neither role searches recipes.
    recipe = {k: settings[k] for k in ('epochs', 'learning_rate', 'effective_batch_size')}
    recipe['data_mixture'] = 'uniform'
    cfg['qualification'] = {'min_samples': settings['min_samples'], 'min_tasks': settings['min_tasks'],
                            'min_domains': 1, 'min_failure_types': 0}
    cfg['data_training']['min_new_verified_train_samples'] = 1
    return cfg, recipe


def train(services, state, data_path, directory, *, role, settings):
    from common import read_jsonl, write_json
    from operators.model_rsi import run
    from librsi.operators.rerest_samples import validate_sample
    if role not in ('student', 'reflector'):
        raise ValueError('Unknown Re-ReST training branch')
    rows = read_jsonl(data_path)
    for sample in rows:
        if sample.get('origin', '').startswith('rerest_'):
            validate_sample(sample, role=role)
        elif role == 'reflector':
            raise ValueError('Reflector pool cannot contain Student supervision')
    cfg, recipe = training_config(services.context, settings, role=role)
    parent = {**state, 'recipe': recipe}
    write_json(Path(directory) / 'rerest-branch.json', {
        'role': role, 'parent_model': state['model'], 'parent_adapter': state.get('adapter_path'),
        'pool': str(data_path), 'recipe': recipe, 'initialization': 'latest_accepted',
        'sampling': 'pooled BFCL; Improve group holdout; no category quotas'})
    return run(parent, str(data_path), cfg, directory, services.context.iteration, [],
               model_policy={'recipe_space': {k: [v] for k, v in recipe.items()}},
               qualification=cfg['qualification'], training_role='data',
               supervision_role='rerest_' + role)
