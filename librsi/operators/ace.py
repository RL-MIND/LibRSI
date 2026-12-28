"""ACE offline adaptation in the Harness slot; shared formal gates own promotion."""
import copy
import json
import math
import random
from pathlib import Path

from librsi.api import Availability, Operator, OperatorResult
from librsi.operators.gepa import split_improve
from librsi.operators.metarsi import SearchLedger, aligned_results
from librsi.third_party.ace.reflector import REFLECTOR_PROMPT, REFLECTOR_PROMPT_NO_GT
from librsi.third_party.ace.curator import CURATOR_PROMPT, CURATOR_PROMPT_NO_GT

ARCHIVE_SHA256 = 'dd97f6db48813f75d6a5c32c30abd38544a13b798d49e5bfee5fc00f006d40c0'


def json_object(text):
    value = json.loads(text)
    if not isinstance(value, dict):
        raise ValueError('ACE role must return a JSON object')
    return value


def trajectory(result):
    """Full saved execution evidence, without silently truncating long episodes."""
    directory = Path(result['episode_dir'])
    for name in ('multi-turn-generation.json', 'static-generation.json', 'partial-trajectory.json'):
        path = directory / name
        if path.is_file():
            return path.read_text(encoding='utf-8')
    raise ValueError('ACE requires a persisted Generator trajectory: ' + str(directory))


class ACEHarness(Operator):
    kind = 'harness'
    domain = 'bfcl'

    def split_rows(self, context):
        from librsi.operator_v1.protocol import enabled, harness_split
        if enabled(context.config):
            return harness_split(context.improve_rows, self.domain, 'ace', context.iteration)
        return split_improve(context.improve_rows, context.config.get('seed', 0),
                             self.params['train_size'], self.params['val_size'], domain=self.domain)

    def question_text(self, row, result):
        return json.dumps({k: row[k] for k in ('task_id', 'messages', 'tools', 'category') if k in row}, ensure_ascii=False)

    def execution_trace(self, result):
        return trajectory(result)

    def __init__(self, train_size=128, val_size=64, num_epochs=1, max_reflection_rounds=3,
                 curator_frequency=1, eval_every=32, max_metric_calls=1024,
                 playbook_token_budget=80000, use_ground_truth=True, post_update_eval=True,
                 reflector='student', curator='student', semantic_dedup=False,
                 refine_every=32, similarity_threshold=0.9, embedding_model='all-mpnet-base-v2'):
        super().__init__()
        self.params = {k: v for k, v in locals().items() if k not in ('self', '__class__')}
        for key in ('train_size', 'val_size', 'num_epochs', 'max_reflection_rounds',
                    'curator_frequency', 'eval_every', 'max_metric_calls',
                    'playbook_token_budget', 'refine_every'):
            if type(self.params[key]) is not int or self.params[key] < 1:
                raise ValueError(key + ' must be a positive integer')
        for key in ('use_ground_truth', 'post_update_eval', 'semantic_dedup'):
            if type(self.params[key]) is not bool:
                raise ValueError(key + ' must be boolean')
        if reflector not in ('student', 'teacher') or curator not in ('student', 'teacher'):
            raise ValueError('ACE roles must use student or teacher')
        if not 0 < similarity_threshold <= 1 or not isinstance(embedding_model, str) or not embedding_model:
            raise ValueError('Invalid ACE embedding settings')
        if max_metric_calls < 2 * val_size + 1:
            raise ValueError('ACE budget must reserve parent and final Improve validation')

    def available(self, context):
        from importlib.util import find_spec
        required = ['tiktoken'] + (['sentence_transformers'] if self.params['semantic_dedup'] else [])
        missing = [name for name in required if find_spec(name) is None]
        if missing:
            return Availability(False, 'ace_missing_dependencies', {'missing': missing,
                                'install': 'requirements-ace.txt'})
        if any(r.get('domain') != self.domain or r.get('split_role') != 'improve' for r in context.improve_rows):
            return Availability(False, 'ace_requires_' + self.domain + '_improve')
        train, val = self.split_rows(context)
        return Availability(bool(train and val), 'ready' if train and val else 'ace_needs_two_groups')

    def improve(self, context, services):
        from common import digest, write_json
        from harness.ace_context import empty_book, render_book, tag_bullets, apply_additions
        p = self.params
        if context.config.get('inference_mode') == 'student_only' and (p['reflector'] != 'student' or p['curator'] != 'student' or p['semantic_dedup']):
            raise ValueError('ACE student_only forbids auxiliary model roles/embeddings')
        train, val = self.split_rows(context)
        if not train or not val:
            return OperatorResult(reason='ace_needs_two_groups')
        base = services.read_harness(context.state)
        initial = copy.deepcopy(base.get('ace', {}).get('playbook', empty_book()))
        base.pop('ace', None)
        binding = digest(dict(base=base, model=context.state.get('model'), adapter=context.state.get('adapter_path'),
                              rows=context.improve_rows, seed=context.config.get('seed', 0), params=p))
        book = copy.deepcopy(self._state.get('working_playbook', initial)) if self._state.get('binding') == binding else initial
        same_binding = self._state.get('binding') == binding
        sweep = self._state.get('epochs', 0) if same_binding else 0
        from librsi.operator_v1.protocol import enabled as operator_v1_enabled
        unified = operator_v1_enabled(context.config)
        cursor = self._state.get('cursor', 0) if same_binding and not unified else 0
        directory = Path(context.workdir) / 'ace'
        ledger = SearchLedger(directory, dict(binding=binding, state=context.state, iteration=context.iteration,
                                              working=book, epochs=sweep, cursor=cursor, archive=ARCHIVE_SHA256))
        from importlib.metadata import version, PackageNotFoundError
        versions = {}
        for package in ('tiktoken', 'sentence-transformers'):
            try:
                versions[package] = version(package)
            except PackageNotFoundError:
                versions[package] = None
        stats = dict(dependency_versions=versions, metric_calls=0, generator_evaluations=0, role_calls=0, invalid_outputs=0,
                     budget_rejected_deltas=0, archive_sha256=ARCHIVE_SHA256, events=[])

        def state_for(value, reflection=''):
            artifact = copy.deepcopy(base)
            artifact['ace'] = {'playbook': copy.deepcopy(value), 'reflection': reflection}
            path = services.save_harness(artifact, directory / 'harnesses')
            return {**context.state, 'harness': str(path)}

        def evaluate(name, value, rows, reflection='', parent=False):
            if stats['metric_calls'] + len(rows) > p['max_metric_calls']:
                raise RuntimeError('ACE metric budget exhausted')
            stats['metric_calls'] += len(rows)
            stats['generator_evaluations'] += 1
            state = context.state if parent else state_for(value, reflection)
            def invoke():
                from controller.call_meter import phase
                with phase('ace-generator'):
                    return aligned_results(services.evaluate_improve(state, directory / 'evaluations' / name, rows=rows), rows)
            results = ledger.step('eval/' + name, dict(state=state, rows=rows), invoke)
            return sum(r['resolved'] for r in results) / len(results), results

        def complete(name, prompt, role, backend):
            stats['role_calls'] += 1
            saved = directory / 'roles' / name / 'request.json'
            if saved.exists():
                old_body = json.loads(saved.read_text())
                old_prompt = old_body['messages'][0]['content']
                def canonical_lines(text):
                    out=[]
                    for line in text.splitlines():
                        try: out.append(json.dumps(json.loads(line),sort_keys=True,ensure_ascii=False))
                        except (ValueError,TypeError): out.append(line)
                    return '\n'.join(out)
                if canonical_lines(prompt) != canonical_lines(old_prompt):
                    raise ValueError('ACE replay prompt has a substantive change')
                assert old_body['seed']==context.seed and old_body['model']==context.state['model']
                prompt=old_prompt
            request = dict(prompt=prompt, role=role, backend=backend, seed=context.seed)
            def invoke():
                from modeling.client import ContextTooLongError, StructuredGenerationError
                try:
                    return {'status':'complete','text':services.ace_complete(prompt, directory / 'roles' / name,
                        role=role, backend=backend, seed=context.seed)}
                except (ContextTooLongError, StructuredGenerationError) as exc:
                    # A confirmed model-level termination is an invalid role output,
                    # not an ambiguous transport event or a reason to abort the sweep.
                    return {'status':'invalid_role_output','error':str(exc),
                            'details':getattr(exc,'details',{}),'records':getattr(exc,'records',[])}
            result = ledger.step('role/' + name, request, invoke)
            if result['status']!='complete':raise ValueError(result['error'])
            return json_object(result['text'])

        def tokens(value):
            return services.ace_token_count(render_book(value))

        def refine(value, name):
            """Optional paper grow/refine: cosine groups, LLM semantic merge, stable first ID."""
            if not p['semantic_dedup'] or len(value['bullets']) < 2:
                return value
            texts = [b['content'] for b in value['bullets']]
            vectors = ledger.step('embeddings/' + name, dict(texts=texts, model=p['embedding_model']),
                lambda: services.ace_embeddings(texts, p['embedding_model']))
            if (len(vectors) != len(texts) or not vectors[0]
                    or any(len(v) != len(vectors[0]) or any(not math.isfinite(x) for x in v)
                           or abs(sum(x*x for x in v) - 1) > 0.01 for v in vectors)):
                raise ValueError('ACE embeddings must be aligned, finite, normalized vectors')
            # Deterministic anchor groups, avoiding transitive low-similarity merges.
            pending, groups = list(range(len(texts))), []
            while pending:
                anchor = pending.pop(0)
                group = [anchor]
                rest = []
                for j in pending:
                    if sum(a*b for a,b in zip(vectors[anchor], vectors[j])) >= p['similarity_threshold']:
                        group.append(j)
                    else:
                        rest.append(j)
                pending = rest
                if len(group) > 1:
                    groups.append(group)
            result = copy.deepcopy(value)
            removed = set()
            for gi, group in enumerate(groups):
                bullets = [value['bullets'][i] for i in group]
                prompt = ('Merge these semantically duplicate ACE bullets into one reusable instruction. '
                          'Preserve distinct useful details; do not invent facts or copy task-specific answers. '
                          'Return JSON {"content":"merged instruction"}.\n' + json.dumps(bullets, ensure_ascii=False))
                try:
                    merged = complete(name + f'-merge-{gi}', prompt, 'refinement', p['curator'])
                    content = merged['content']
                    if set(merged) != {'content'} or not isinstance(content, str) or not content.strip():
                        raise ValueError('Invalid merged bullet')
                    trial = copy.deepcopy(result)
                    kept = trial['bullets'][group[0]]
                    kept.update(content=content.strip(), helpful=sum(b['helpful'] for b in bullets),
                                harmful=sum(b['harmful'] for b in bullets))
                    from harness.ace_context import validate_context
                    validate_context({'playbook': trial, 'reflection': ''})
                    result = trial
                    removed.update(group[1:])
                    stats['events'].append(dict(event='semantic_merge', kept=kept['id'],
                                                 removed=[b['id'] for b in bullets[1:]]))
                except (ValueError, KeyError, TypeError):
                    stats['invalid_outputs'] += 1
            result['bullets'] = [b for i,b in enumerate(result['bullets']) if i not in removed]
            return result

        # Establish dependencies/tokenizer before spending model calls.
        if tokens(book) > p['playbook_token_budget']:
            raise ValueError('Existing ACE playbook exceeds configured token budget; use a new configuration')
        parent_score, _ = evaluate('parent-validation', initial, val, parent=True)
        best_score, best_book = parent_score, None
        processed = 0
        last_validated = None

        def validate(name):
            nonlocal best_score, best_book, last_validated
            score, _ = evaluate(name, book, val)
            last_validated = digest(book)
            stats['events'].append(dict(event='improve_validation', name=name, score=score))
            if score > best_score:
                best_score, best_book = score, copy.deepcopy(book)

        stop = False
        pending_reflections = copy.deepcopy(self._state.get('pending_reflections', [])) if same_binding else []
        next_epoch, next_cursor = sweep, cursor
        for epoch in range(p['num_epochs']):
            order = list(train)
            if not unified:
                random.Random(context.config.get('seed', 0) + sweep + epoch).shuffle(order)
            for index, row in enumerate(order):
                if epoch == 0 and index < cursor:
                    continue
                # Reserve worst-case full retry sequence, optional post-update evaluation, and final validation.
                reserve = 1 + p['max_reflection_rounds'] + int(p['post_update_eval']) + len(val)
                if stats['metric_calls'] + reserve > p['max_metric_calls']:
                    stop = True
                    break
                label = f'e{sweep+epoch:04d}-s{index:04d}'
                _, results = evaluate(label + '-initial', book, [row])
                result = results[0]
                question = self.question_text(row, result)
                reflection = None
                for attempt in range(p['max_reflection_rounds']):
                    trace = self.execution_trace(result)
                    try:
                        citations = complete(label + f'-a{attempt}-usage',
                            'Report which ACE bullet IDs you used or found relevant in this actual execution. '
                            'Return only JSON {"bullet_ids": []}; use only listed IDs. Do not solve the task again.\n'
                            + question + '\nPlaybook:\n' + render_book(book) + '\nExecution:\n' + trace,
                            'usage', 'student')
                        cited = citations['bullet_ids']
                        active = {b['id']: b for b in book['bullets']}
                        if (set(citations) != {'bullet_ids'} or not isinstance(cited, list)
                                or any(not isinstance(i, str) or i not in active for i in cited)
                                or len(cited) != len(set(cited))):
                            raise ValueError('Invalid Generator citation report')
                        feedback = json.dumps({k: result.get(k) for k in
                            ('resolved', 'failure_labels', 'detail', 'termination')}, ensure_ascii=False)
                        used = json.dumps([active[i] for i in cited], ensure_ascii=False)
                        if p['use_ground_truth']:
                            reference = json.dumps({k:v for k,v in row.items() if k not in
                                ('messages', 'tools', 'task_id', 'domain', 'split_role', 'split_group', 'category')}, ensure_ascii=False)
                            prompt = REFLECTOR_PROMPT.format(question, trace, trace, reference, feedback, used)
                        else:
                            prompt = REFLECTOR_PROMPT_NO_GT.format(question, trace, trace, feedback, used)
                        reflection = complete(label + f'-a{attempt}-reflect', prompt, 'reflector', p['reflector'])
                        if not all(isinstance(reflection.get(k), str) for k in
                            ('reasoning', 'error_identification', 'root_cause_analysis', 'correct_approach', 'key_insight')):
                            raise ValueError('Incomplete ACE reflection')
                        book = tag_bullets(book, reflection['bullet_tags'], cited)
                    except (ValueError, KeyError, TypeError):
                        stats['invalid_outputs'] += 1
                        reflection = None
                        break
                    if result['resolved']:
                        break
                    _, retry = evaluate(label + f'-a{attempt}-retry', book, [row], json.dumps(reflection, ensure_ascii=False))
                    result = retry[0]
                processed += 1
                next_epoch, next_cursor = sweep + epoch, index + 1
                if next_cursor == len(order):
                    next_epoch, next_cursor = sweep + epoch + 1, 0
                if reflection is not None:
                    pending_reflections.append(reflection)
                if pending_reflections and (processed % p['curator_frequency'] == 0 or index + 1 == len(order)):
                    template = CURATOR_PROMPT if p['use_ground_truth'] else CURATOR_PROMPT_NO_GT
                    prompt = template.format(token_budget=p['playbook_token_budget'], current_step=processed,
                        total_samples=len(train)*p['num_epochs'], playbook_stats=json.dumps(dict(bullets=len(book['bullets']), tokens=tokens(book))),
                        recent_reflection=json.dumps(pending_reflections, ensure_ascii=False), current_playbook=render_book(book), question_context=question)
                    try:
                        delta = complete(label + '-curate', prompt, 'curator', p['curator'])
                        trial = apply_additions(book, delta['operations'])
                        if processed % p['refine_every'] == 0 or tokens(trial) > p['playbook_token_budget']:
                            trial = refine(trial, label)
                        if tokens(trial) <= p['playbook_token_budget']:
                            book = trial
                        else:
                            stats['budget_rejected_deltas'] += 1
                    except (ValueError, KeyError, TypeError):
                        stats['invalid_outputs'] += 1
                    pending_reflections = []
                if p['post_update_eval']:
                    evaluate(label + '-post-curator', book, [row])
                if processed % p['eval_every'] == 0 and stats['metric_calls'] + 2*len(val) <= p['max_metric_calls']:
                    validate(label + '-validation')
            if stop:
                break
        if last_validated != digest(book):
            validate('final-validation')
        self._state = dict(binding=binding, working_playbook=book, epochs=next_epoch, cursor=next_cursor, pending_reflections=pending_reflections,
                           processed_total=(self._state.get('processed_total', 0) if same_binding else 0) + processed)
        stats.update(processed=processed, parent_improve_score=parent_score, best_improve_score=best_score,
                     working_bullets=len(book['bullets']), budget_stopped=stop,
                     selected_bullets=len(best_book['bullets']) if best_book is not None else None,
                     params=p, partition=dict(train=[r['task_id'] for r in train], validation=[r['task_id'] for r in val]))
        write_json(directory / 'summary.json', stats)
        return OperatorResult(state_for(best_book) if best_book is not None else None,
                              stats, None if best_book is not None else 'ace_retained_parent')
