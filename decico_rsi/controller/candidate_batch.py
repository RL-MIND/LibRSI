"""Bounded same-parent candidates; selection measurements precede one commit.

No held-out outcome enters proposal generation. Each finalist buys a complete
old/new paired evaluation, with its own durable evaluation paths and receipts.
"""
import copy
from pathlib import Path

from budgets import ceiling
from common import digest, file_sha256, read_json, write_json
from controller.state_assets import fingerprint
from infra import InspectionRequired

DEFAULTS = dict(version=1, enabled=False, harness_selection_candidates=2,
                model_selection_candidates=2, explore_model_after_success=True,
                freeze_posterior=True, selection_episode_budget=1932)


def settings(config):
    raw = config.get('candidate_batch', {})
    if not isinstance(raw, dict) or set(raw) - set(DEFAULTS):
        raise ValueError('Unknown candidate_batch settings')
    cfg = {**DEFAULTS, **raw}
    if type(cfg['version']) is not int or cfg['version'] != 1:
        raise ValueError('candidate_batch.version must be 1')
    for key in ('enabled', 'explore_model_after_success', 'freeze_posterior'):
        if type(cfg[key]) is not bool:
            raise ValueError(key + ' must be boolean')
    for key in ('harness_selection_candidates', 'model_selection_candidates'):
        if type(cfg[key]) is not int or not 1 <= cfg[key] <= 2:
            raise ValueError(key + ' must be 1 or 2')
    if cfg['selection_episode_budget'] is not None and (type(cfg['selection_episode_budget']) is not int or cfg['selection_episode_budget'] < 1):
        raise ValueError('Positive selection episode budget required')
    return cfg


def enabled(config, operator=None):
    return settings(config)['enabled'] and operator in (None, 'harness', 'model')


def limit(config, operator):
    return settings(config)[operator + '_selection_candidates'] if enabled(config, operator) else 1


def validate(config):
    cfg = settings(config)
    if not cfg['enabled']:
        return
    if (not config.get('nested_rsi', {}).get('enabled') or
            config.get('harness_search', {}).get('local_rule') != 'net_gain' or
            config.get('gate_confirmation_scope', 'full') != 'full' or
            config.get('fixed1', {}).get('decision_tree_version') != 2):
        raise ValueError('Candidate batches require nested net-gain sessions and tree-2 full selection')
    from controller.assistance_protocol import use_session_engine
    if not use_session_engine(config) or not cfg['freeze_posterior']:
        raise ValueError('Candidate batches require the durable session engine and frozen posterior')
    repeats = 1 + config.get('gate_confirm_reruns', 2)
    selection_count = config.get('selection_tasks')
    if type(selection_count) is not int or selection_count < 1:
        raise ValueError('A finite full selection task count is required')
    for operator in ('harness', 'model'):
        n = config['nested_rsi'][operator]
        k = limit(config, operator)
        if k > n['max_candidates']:
            raise ValueError('Finalist limit exceeds generation slots')
        t = config['operator_assistance'][operator]
        local = (1 + n['max_candidates']) * (n['target_tasks'] + n['control_tasks']) * n['repeats']
        transfer = k * 2 * (t['transfer_target_tasks'] + t['transfer_control_tasks']) * n['repeats']
        if ceiling(n['max_episodes']) < local + transfer:
            raise ValueError(operator + ' episode budget cannot cover generation and finalist observations')
        if ceiling(cfg['selection_episode_budget']) < 2 * selection_count * repeats * k:
            raise ValueError('Selection episode budget cannot cover full paired finalists')


def freeze(path, value):
    """An immutable manifest: replays must name the identical assets and order."""
    path = Path(path)
    wrapped = {'value': value, 'sha256': digest(value)}
    if path.exists():
        if read_json(path) != wrapped:
            raise InspectionRequired('Frozen candidate batch changed: ' + str(path))
    else:
        write_json(path, wrapped)
    return value


def finalists(trials, maximum):
    """Rank complete local passes; remove equivalent actual interventions."""
    ordered = sorted((t for t in trials if t.get('complete') is True and
                      t.get('local', {}).get('local_pass') is True),
                     key=lambda t: (-t['local']['net'], t['index']))
    result, seen = [], set()
    for trial in ordered:
        state = trial['candidate']
        assets = fingerprint(state)
        identity = digest({'harness': assets['harness'], 'adapter': assets['adapter'],
                           'recipe': state.get('recipe')})
        if identity in seen:
            continue
        seen.add(identity)
        result.append({'candidate_id': f"candidate-{trial['index']:03d}",
                       'index': trial['index'], 'state': copy.deepcopy(state),
                       'assets': assets, 'info': copy.deepcopy(trial['info']),
                       'local': copy.deepcopy(trial['local'])})
        if len(result) == maximum:
            break
    return result


def evaluate_gate(parent, candidate, rows, config, scheduler, directory, iteration, evaluated):
    """The inherited gate semantics, including all paired repeats and coverage."""
    from controller.parallel_seeds import seed_pool
    from harness import confirmation, evaluator
    from benchmarks.robust_gate import selection as robust_selection
    directory = Path(directory)
    paired = None
    scope = config.get('gate_confirmation_scope', 'full')
    reruns = scheduler['gate_confirm_reruns']
    if scope == 'full' and reruns and config.get('parallel_evaluation', {}).get('enabled'):
        def measure_pair(index):
            result = {}
            order = ('baseline', 'candidate') if index % 2 == 0 else ('candidate', 'baseline')
            for side in order:
                current = parent if side == 'baseline' else candidate
                path = (directory / ('gate-' + side) if index == 0 else
                        directory / 'gate-confirm' / f'{side}-{index-1}')
                result[side] = evaluated(rows, current, path,
                    repeat_id=None if index == 0 else f'confirmation-{index-1}')
            return result
        with seed_pool(config, directory / 'gate-parallel-seeds', 1 + reruns) as mapped:
            paired = mapped(measure_pair, range(1 + reruns))
    if paired is not None:
        reference, after = paired[0]['baseline'], paired[0]['candidate']
    else:
        reference = evaluated(rows, parent, directory / 'gate-baseline')
        after = evaluated(rows, candidate, directory / 'gate-candidate')
    raw = evaluator.paired_gate(reference, after, config['acceptance_alpha'],
                               acceptance_rule=config.get('acceptance_rule', 'significance'))

    def side_rerun(subset, side, attempt):
        if paired is not None:
            return paired[attempt + 1][side]
        return evaluated(subset, parent if side == 'baseline' else candidate,
                         directory / 'gate-confirm' / f'{side}-{attempt}',
                         repeat_id=f'confirmation-{attempt}')
    gate, confirmed = confirmation.confirm_gate(raw, reference, after, rows, side_rerun,
        output=directory / 'gate-confirm' / 'confirmation.json', reruns=reruns, scope=scope,
        parallel_config={} if paired is not None else config)
    if config.get('robust_gate'):
        robust = robust_selection(rows, reference, after, confirmed, config, iteration)
        gate = {**gate, 'accepted': robust['accepted'], 'delta': robust['delta'],
                'acceptance_rule': robust.get('acceptance_rule', 'source_balanced_cluster_bootstrap'),
                'robust': robust}
    evidence = {str(p.relative_to(directory)): file_sha256(p) for p in directory.rglob('*')
                if p.is_file() and p.name in ('evaluation-request.json', 'evaluation-complete.json',
                    'evaluation-tasks.json', 'summary.json', 'outcome.json', 'confirmation.json')}
    return {'reference': reference, 'after': after, 'gate': gate, 'raw_gate': raw,
            'evidence_sha256': evidence,
            'confirmation': confirmed, 'output_tokens': reference['output_tokens'] +
            after['output_tokens'] + (confirmed.get('output_tokens') or 0)}


def compare(parent, candidates, rows, config, scheduler, directory, iteration, evaluated, *, operator):
    """Pause an incomplete batch; never commit an early pass or invent zeros."""
    from controller.stage_journal import run_once
    from controller.reporting import selection_metrics
    directory = Path(directory)
    if not candidates or len(candidates) > limit(config, operator):
        raise InspectionRequired('Invalid finalist count')
    identities = [c['candidate_id'] for c in candidates]
    if len(set(identities)) != len(identities) or any(
            cid != f"candidate-{c['index']:03d}" for cid, c in zip(identities, candidates)):
        raise InspectionRequired('Invalid or duplicate candidate identity')
    episodes = 2 * len(rows) * (1 + scheduler['gate_confirm_reruns']) * len(candidates)
    if episodes > ceiling(settings(config)['selection_episode_budget']):
        raise InspectionRequired('Frozen selection episode budget exhausted before dispatch')
    parent_assets = fingerprint(parent)
    manifest = {'version': 1, 'operator': operator, 'parent_state_sha256': digest(parent), 'parent_assets': parent_assets,
                'selection_rows_sha256': digest(rows), 'selection_episodes': episodes,
                'candidates': candidates}
    freeze(directory / 'manifest.json', manifest)
    measurements, outcomes = [], {}
    for candidate in candidates:
        cid, state = candidate['candidate_id'], candidate['state']
        from controller.nested_search import enforce_surface
        enforce_surface(operator, parent, state)
        if fingerprint(state) != candidate['assets'] or fingerprint(parent) != parent_assets:
            raise InspectionRequired('Parent/candidate assets changed before selection')
        try:
            outcome = run_once(directory / cid / 'completed',
                {'manifest_sha256': digest(manifest), 'candidate_id': cid,
                 'config': config, 'scheduler': scheduler, 'iteration': iteration},
                lambda: evaluate_gate(parent, state, rows, config, scheduler,
                                      directory / cid, iteration, evaluated))
        except ValueError as exc:
            raise InspectionRequired('Unjudgeable batch selection evidence: ' + str(exc)) from exc
        for relative, checksum in outcome['evidence_sha256'].items():
            path = directory / cid / relative
            if (not path.resolve().is_relative_to((directory / cid).resolve()) or
                    not path.is_file() or file_sha256(path) != checksum):
                raise InspectionRequired('Completed candidate evaluation evidence changed')
        if fingerprint(state) != candidate['assets'] or fingerprint(parent) != parent_assets:
            raise InspectionRequired('Parent/candidate assets changed during selection')
        outcomes[cid] = outcome
        measurements.append({'candidate_id': cid, 'candidate_state': state,
            'assets': candidate['assets'], 'proposal_decision_id':
                (candidate['info'].get('bayes_decision') or {}).get('decision_id'),
            'local': candidate['local'], 'transfer': candidate.get('transfer'),
            'gate_passed': outcome['gate']['accepted'], 'committed': False,
            'measured_gain': outcome['gate']['delta'], 'gate': outcome['gate'],
            'baseline_metrics': selection_metrics(outcome['reference'], config, rows),
            'candidate_metrics': selection_metrics(outcome['after'], config, rows),
            'confirmation': {k: outcome['confirmation'].get(k) for k in
                ('reruns', 'scope', 'mean_success_rate', 'measurements', 'discordant', 'note')}})
    passed = [m for m in measurements if m['gate_passed']]
    if fingerprint(parent) != parent_assets or any(fingerprint(c['state']) != c['assets'] for c in candidates):
        raise InspectionRequired('Frozen batch assets changed before the single commit')
    ranked = sorted(passed or measurements, key=lambda m: (-m['measured_gain'], m['candidate_id']))
    representative = ranked[0]['candidate_id']
    winner = representative if passed else None
    for measurement in measurements:
        measurement['selected_for_commit'] = measurement['candidate_id'] == winner
    receipt = {'version': 1, 'status': 'evaluated_pending_commit', 'batch_id': digest(manifest),
        'parent_state_sha256': digest(parent), 'winner_id': winner,
        'representative_id': representative, 'selection_episodes': episodes,
        'candidates': measurements,
        'output_tokens': sum(o['output_tokens'] for o in outcomes.values())}
    freeze(directory / 'decision.json', receipt)
    chosen = next(c for c in candidates if c['candidate_id'] == representative)
    return chosen, outcomes[representative], receipt
