"""ToolGrad's answer-first workflow builder (paper section 4).

The generator receives a tool catalog and a teacher backend, never a Student
state, diagnosis, benchmark query, or held-out benchmark result.
"""
import copy
import json
import random
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from pathlib import Path

from jsonschema import validate


def receipt_path(path):
    """Retain logical receipt paths when a campaign moves between checkouts."""
    import os
    resolved = Path(path).resolve()
    logical = os.environ.get('LIBRSI_TOOLGRAD_RECEIPT_ROOT')
    if logical:
        from project_paths import PROJECT_ROOT
        root = Path(logical)
        if not root.is_absolute() or root.resolve() != PROJECT_ROOT.resolve():
            raise ValueError('ToolGrad receipt root must resolve to this checkout')
        return str(root / resolved.relative_to(PROJECT_ROOT.resolve()))
    return str(resolved)

PROPOSER = '''Extend the current executable workflow to cover a useful, more
complex task. Choose APIs from the supplied mini-batch and propose actionable
imperative instructions for independent executor agents. Instructions must
contain concrete inputs; they may use earlier workflow outputs. Return JSON:
{"proposals":[{"id":"p1","apis":["api_name"],"instruction":"..."}]}.
Return at most num_proposals proposals; an empty list means no extension.'''
EXECUTOR = '''Explore the proposed APIs following the instruction. Return JSON
{"name":"api_name","arguments":{...}} for one concrete API call. Use observed
results to correct bad parameters on a later attempt. Never invent outputs.
Return {"stop":true} when no reasonable call remains.'''
VALIDATOR = '''Assess whether this actual API response is usable and addresses
the proposed instruction. Empty responses, errors, unrelated results and binary
payloads are failures. Return JSON {"success":true|false,"reason":"..."}.'''
SELECTOR = '''Choose one successful execution that best extends the workflow.
Return JSON {"id":"proposal_id","chain":"existing_chain_id or -1",
"reason":"..."}. Append to an existing chain when the new call depends on its
outputs or continues its purpose. Use -1 for an independent chain. You may
return {"id":null} if none is useful. This selection is the textual gradient.'''
UPDATER = '''Given only the recorded executable chains, produce a natural user
query that implicitly requires ALL calls and a response supported by the actual
outputs. Include necessary concrete inputs. Do not mention API names, tools,
functions, endpoints or implementation. Return JSON {"query":"...",
"response":"..."}. Never return or edit the chains themselves.'''


class InvalidGeneration(ValueError):
    """A bounded model-format failure; not an infrastructure outage."""


def usable_response(value):
    """Reject explicit API errors/empty payloads before the semantic check."""
    if value is None or value == '' or value == [] or value == {}:
        return False
    if isinstance(value, dict):
        if any(value.get(k) not in (None, '', False, 0, [], {}) for k in ('error', 'errors', 'exception')):
            return False
        if value.get('success') is False:
            return False
        if 'response' in value:
            return usable_response(value['response'])
        return any(usable_response(v) for v in value.values())
    if isinstance(value, list):
        return any(usable_response(v) for v in value)
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.startswith('Error during execution:'):
            return False
        if stripped.lower() in ('', 'null', 'none', '{}', '[]'):
            return False
        if stripped.startswith(('<!DOCTYPE', '<html', '%PDF', 'data:image/', 'iVBORw0KGgo')):
            return False
        try:
            parsed = json.loads(stripped)
        except ValueError:
            return True
        return usable_response(parsed) if parsed != value else True
    return True


def execute_proposal(proposal, catalog, backend, directory, max_attempts, seed):
    from common import write_json
    names = proposal['apis']
    tools = {name: catalog[name] for name in names}
    attempts = []
    report = {'id': proposal['id'], 'success': False, 'attempts': attempts}
    for attempt in range(max_attempts):
        where = directory / str(attempt)
        try:
            call = backend.complete('execute', EXECUTOR,
                {'instruction': proposal['instruction'],
                 'apis': [t['schema'] for t in tools.values()], 'attempts': attempts},
                where / 'plan', seed + attempt * 2)
            if call.get('stop') is True:
                break
            name, arguments = call.get('name'), call.get('arguments')
            if not isinstance(name, str) or name not in tools or not isinstance(arguments, dict):
                raise InvalidGeneration('Executor selected an unavailable API or invalid arguments')
            from jsonschema.exceptions import ValidationError
            try:
                validate(arguments, tools[name]['schema']['function']['parameters'])
            except ValidationError as exc:
                attempts.append({'call': call, 'success': False, 'error': exc.message})
                continue
            # The backend stores the actual response and request before judging.
            output = backend.execute(tools[name], arguments, where / 'execution')
            success, reason = False, 'empty_or_error_response'
            if usable_response(output):
                judgment = backend.complete('validate', VALIDATOR,
                    {'instruction': proposal['instruction'], 'call': call, 'output': output},
                    where / 'judge', seed + attempt * 2 + 1)
                success = judgment.get('success') is True
                reason = str(judgment.get('reason', ''))
            observed = {'name': name, 'arguments': arguments, 'output': output,
                        'success': success, 'reason': reason,
                        'receipt': receipt_path(where / 'execution' / 'result.json')}
            attempts.append(observed)
            if success:
                report.update(success=True, step=observed)
                break
        except InvalidGeneration as exc:
            attempts.append({'success': False, 'error': str(exc)})
    write_json(directory / 'report.json', report)
    return report


def generate(catalog, backend, directory, *, seed, steps=10, batch_size=50,
             num_proposals=3, max_attempts=3, workers=3):
    """One independent workflow; every committed extension updates q and r."""
    from common import write_json
    directory = Path(directory)
    by_name = {t['schema']['function']['name']: t for t in catalog}
    workflow = {'chains': {}, 'query': '', 'response': ''}
    trace = []
    for index in range(steps):
        if hasattr(backend, 'begin_step'):
            backend.begin_step(copy.deepcopy(workflow))
        where = directory / 'steps' / str(index)
        rng = random.Random(seed * steps + index + 1)
        batch = rng.sample(list(by_name), min(batch_size, len(by_name)))
        record = {'index': index, 'batch': batch, 'before': copy.deepcopy(workflow)}
        try:
            proposed = backend.complete('propose', PROPOSER,
                {'workflow': workflow, 'apis': [by_name[n]['schema'] for n in batch],
                 'num_proposals': num_proposals}, where / 'propose', seed + index * 100)
            proposals = proposed.get('proposals')
            if not isinstance(proposals, list) or len(proposals) > num_proposals:
                raise InvalidGeneration('Invalid proposal count')
            seen = set()
            for p in proposals:
                if (not isinstance(p, dict) or not isinstance(p.get('id'), str)
                    or not p['id'] or p['id'] in seen or not isinstance(p.get('apis'), list)
                    or not p['apis'] or any(n not in batch for n in p['apis'])
                    or not isinstance(p.get('instruction'), str) or not p['instruction'].strip()):
                    raise InvalidGeneration('Invalid or out-of-batch API proposal')
                seen.add(p['id'])
            record['proposals'] = proposals
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [pool.submit(copy_context().run, execute_proposal, p, by_name,
                    backend, where / 'executors' / str(i), max_attempts,
                    seed + index * 100 + i * 10 + 1) for i, p in enumerate(proposals)]
                reports = [f.result() for f in futures]
            record['reports'] = reports
            good = {r['id']: r for r in reports if r['success']}
            if good:
                chosen = backend.complete('select', SELECTOR,
                    {'workflow': workflow, 'reports': list(good.values())},
                    where / 'select', seed + index * 100 + 80)
                record['selection'] = chosen
                if chosen.get('id') is not None:
                    if not isinstance(chosen['id'], str) or chosen['id'] not in good:
                        raise InvalidGeneration('Selector chose an unsuccessful execution')
                    chain = chosen.get('chain')
                    chains = copy.deepcopy(workflow['chains'])
                    if chain == '-1' or (type(chain) is int and chain == -1):
                        chain = 'chain_' + str(len(chains) + 1)
                        chains[chain] = []
                    elif not isinstance(chain, str) or chain not in chains:
                        raise InvalidGeneration('Selector chose an unknown chain')
                    selected_step = good[chosen['id']]['step']
                    selected_step['sequence'] = index
                    chains[chain].append(copy.deepcopy(selected_step))
                    qr = backend.complete('update', UPDATER, {'chains': chains},
                                          where / 'update', seed + index * 100 + 90)
                    if any(not isinstance(qr.get(k), str) or not qr[k].strip() for k in ('query', 'response')):
                        raise InvalidGeneration('Updater returned no query/response')
                    workflow = {'chains': chains, 'query': qr['query'], 'response': qr['response']}
        except InvalidGeneration as exc:
            # Keep the last valid workflow; malformed generation cannot erase it.
            record['rejection'] = str(exc)
        record['after'] = copy.deepcopy(workflow)
        trace.append(record)
        write_json(where / 'step.json', record)
    result = {'seed': seed, 'workflow': workflow, 'trace': trace}
    write_json(directory / 'workflow.json', result)
    return result
