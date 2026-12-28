"""Independent, bounded BFCL adaptation of LLAMBO's discriminative BO route.

Upstream algorithm reference: tennisonliu/LLAMBO at UPSTREAM_COMMIT.
No upstream source is vendored; provider calls use LibRSI's metered services.
"""
import copy
import json
import math
import random
import statistics
from pathlib import Path

from librsi.api import Availability, Operator, OperatorResult
from librsi.operators.metarsi import SearchLedger, aligned_results

UPSTREAM_COMMIT = '196fe237f60a3d3a2fa53cbf8f474ec20a01dd57'


def expected_improvement(mean, std, best):
    """Gaussian EI for maximization; zero variance has an exact limit."""
    if std <= 0:
        return max(0.0, mean - best)
    z = (mean - best) / std
    return ((mean - best) * (1 + math.erf(z / math.sqrt(2))) / 2
            + std * math.exp(-z*z/2) / math.sqrt(2*math.pi))


def score(summary, rows):
    results = aligned_results(summary, rows)
    return sum(r['resolved'] for r in results) / len(results)


class LLAMBOModel(Operator):
    kind = 'model'
    domain = 'bfcl'

    def evaluation_rows(self, context):
        from common import digest
        return sorted(context.improve_rows, key=lambda r: digest([context.seed, r]))[:self.params['eval_size']]

    def __init__(self, max_trainings=2, n_candidates=4, surrogate_samples=3,
                 eval_size=32, proposal_attempts=2, alpha=-0.2):
        super().__init__()
        values = dict(max_trainings=max_trainings, n_candidates=n_candidates,
                      surrogate_samples=surrogate_samples, eval_size=eval_size,
                      proposal_attempts=proposal_attempts)
        for name, value in values.items():
            if name == 'eval_size' and value is None and self.domain in ('alfworld', 'webshop'):
                continue
            if type(value) is not int or not 1 <= value <= 256:
                raise ValueError(name + ' must be an integer in [1, 256]')
        if surrogate_samples < 2:
            raise ValueError('surrogate_samples must be at least two')
        if type(alpha) not in (float, int) or not math.isfinite(alpha) or not -1 <= alpha <= 1:
            raise ValueError('alpha must be finite and in [-1, 1]')
        self.params = {**values, 'alpha': alpha}

    def available(self, c):
        from modeling.recipe_space import KEYS, validate_space
        if not c.model_qualification.get('qualified'):
            return Availability(False, 'formal_data_unqualified')
        if not c.state.get('data_path') or not Path(c.state['data_path']).is_file():
            return Availability(False, 'accepted_pool_missing')
        if not c.improve_rows:
            return Availability(False, 'improve_empty')
        try:
            validate_space(c.config.get('recipe_space'))
            if set(c.config['recipe_space']) != KEYS:
                raise ValueError('four-dimensional epoch recipe required')
        except (ValueError, TypeError):
            return Availability(False, 'unsupported_recipe_space')
        return Availability(True)

    def improve(self, c, services):
        from common import digest, write_json
        from controller.assistance_protocol import TrainingHealthRejected
        from controller.state_assets import fingerprint
        from librsi.operator_v1.protocol import enabled as operator_v1_enabled
        if operator_v1_enabled(c.config):
            from librsi.operator_v1.hp import validate_candidate as _validate_candidate
            validate_candidate = lambda recipe, reference, space, history: _validate_candidate(recipe, reference, [entry['recipe'] for entry in history])
        else:
            from modeling.recipe_space import validate_candidate
        from librsi.operators.llambo_services import reference_recipe
        if not self.available(c).available:
            return OperatorResult(reason=self.available(c).reason)
        p = self.params
        out = c.workdir / 'llambo'
        rows = c.config['_operator_v1_hp_panel'] if operator_v1_enabled(c.config) else self.evaluation_rows(c)
        if not rows:
            return OperatorResult(reason='no_search_validation_rows')
        reference = reference_recipe(c)
        binding = {'state': c.state, 'assets': fingerprint(c.state), 'config': c.config,
                   'diagnosis': c.diagnosis, 'rows': rows, 'seed': c.seed, 'params': p,
                   'upstream': UPSTREAM_COMMIT}
        identity = digest(binding)
        # Context-scoped observations: no stationary-function assumption across
        # changes to the accepted model, pool, Harness, diagnosis or protocol.
        history = copy.deepcopy(self._state.get('observations', [])) if self._state.get('context') == identity else []
        ledger = SearchLedger(out, binding)
        if operator_v1_enabled(c.config):
            from librsi.operator_v1.hp import macro_score
            def objective(summary, rows): return macro_score(aligned_results(summary, rows), rows)
        else:
            objective = score
        baseline = ledger.step('baseline', {'context': identity},
            lambda: objective(services.evaluate_improve(c.state, out/'baseline', rows=rows), rows))
        best_score, best_candidate, best_info = baseline, None, None
        trials, rejections, calls, stop_reason = [], [], 0, None

        def query(name, payload, seed):
            nonlocal calls
            calls += 1
            return ledger.step(name, {'payload': payload, 'seed': seed},
                lambda: services.llambo_complete(payload, out/name, seed=seed))

        for trial in range(p['max_trainings']):
            observed = [{ 'recipe': h['recipe'], 'score': h['score']} for h in history]
            base_payload = {'task': f'Maximize mean {self.domain.upper()} task success after fixed LoRA SFT.',
                'space': c.config['recipe_space'], 'reference_recipe': reference,
                'constraints': ('Change one to four dimensions from reference_recipe. ' if operator_v1_enabled(c.config) else 'Change exactly one or two dimensions from reference_recipe. ') +
                    'Do not change data membership, initialization, Harness or loss family. '
                    'Respect numeric precision. Avoid all previously evaluated recipes.',
                'semantics': {'learning_rate': 'Search on a logarithmic scale.',
                    'effective_batch_size': 'Examples per optimizer update.',
                    'epochs': 'Complete passes over the accepted training pool.',
                    'failure_weight': 'Within-category failed-example loss weight; category mass is fixed.'},
                'observations': observed}
            if rejections:
                base_payload['training_rejected_recipes'] = [r['recipe'] for r in rejections]
            scores = [h['score'] for h in history]
            target = (max(scores) + p['alpha'] * (max(scores)-min(scores))) if scores else None
            candidates, invalid = [], []
            for attempt in range(p['proposal_attempts']):
                payload = {**base_payload, 'stage': 'warmstart' if not history else 'sample',
                    'target_score': target, 'count': p['n_candidates'],
                    'response_schema': {'recipes': ['complete recipe object']},
                    'rejected': invalid}
                raw = query(f't{trial}-sample-{attempt}', payload, c.seed+trial*100+attempt)
                try:
                    proposed = json.loads(raw)['recipes']
                    if not isinstance(proposed, list) or len(proposed) > p['n_candidates']:
                        raise ValueError('recipes must be a bounded list')
                    for recipe in proposed:
                        try:
                            legal = validate_candidate(recipe, reference, c.config['recipe_space'], history + rejections)
                            if legal not in candidates:
                                candidates.append(legal)
                        except (ValueError, TypeError) as exc:
                            invalid.append(str(exc))
                except (ValueError, TypeError, KeyError) as exc:
                    invalid.append(str(exc))
                if candidates:
                    break
            if not candidates:
                stop_reason = 'no_valid_recipe'
                break
            ranking = []
            if history:
                predictions = [[] for _ in candidates]
                for sample in range(p['surrogate_samples']):
                    examples = copy.deepcopy(observed)
                    random.Random(c.seed+trial*100+sample).shuffle(examples)
                    payload = {**base_payload, 'stage': 'surrogate', 'observations': examples,
                        'candidates': candidates,
                        'instruction': 'Predict the measured success rate for EACH candidate, in order. '
                            'Return one plausible draw per candidate, reflecting uncertainty from sparse observations.',
                        'response_schema': {'scores': ['number in [0,1] per candidate']}}
                    raw = query(f't{trial}-surrogate-{sample}', payload, c.seed+trial*100+10+sample)
                    try:
                        values = json.loads(raw)['scores']
                        if (not isinstance(values, list) or len(values) != len(candidates)
                            or any(type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 1 for v in values)):
                            raise ValueError('Invalid surrogate scores')
                    except (ValueError, TypeError, KeyError):
                        stop_reason = 'invalid_surrogate'
                        break
                    for bucket, value in zip(predictions, values):
                        bucket.append(value)
                if stop_reason:
                    break
                for recipe, draws in zip(candidates, predictions):
                    mean, std = statistics.mean(draws), statistics.pstdev(draws)
                    ranking.append({'recipe': recipe, 'mean': mean, 'std': std,
                                    'ei': expected_improvement(mean, std, max(scores)), 'draws': draws})
                selected = max(ranking, key=lambda entry: entry['ei'])['recipe']
            else:
                selected = candidates[0]
            write_json(out/f't{trial}-acquisition.json', {'candidates': candidates,
                'ranking': ranking, 'selected': selected, 'invalid': invalid,
                'target_score': target, 'mode': 'ei' if history else 'zero_shot_warmstart'})
            def train():
                try:
                    return services.train_recipe(selected, out/f't{trial}-training',
                                                 history=history, context_identity=identity)
                except TrainingHealthRejected as exc:
                    return None, exc.health

            trained, info = ledger.step(f't{trial}-train',
                {'recipe': selected, 'context': identity, 'history': history}, train)
            if trained is None:
                rejections.append({'recipe': selected, 'health': info})
                continue
            # Verify cached or freshly trained candidates before evaluating them.
            from librsi.runtime import validate_candidate as validate_state
            validate_state('model', c.state, trained)
            measured = ledger.step(f't{trial}-evaluate', {'candidate': trained, 'assets': fingerprint(trained)},
                lambda: objective(services.evaluate_improve(trained, out/f't{trial}-eval', rows=rows), rows))
            observation = {'recipe': selected, 'score': measured,
                           'pool_sha256': binding['assets']['accepted_pool']}
            history.append(observation)
            trials.append({'recipe': selected, 'score': measured, 'training': info})
            if measured > best_score:
                best_score, best_candidate, best_info = measured, trained, info
        self._state = {'context': identity, 'observations': history}
        metadata = {'method': f'llambo_{self.domain}_discriminative', 'upstream_commit': UPSTREAM_COMMIT,
            'context_sha256': identity, 'baseline_score': baseline, 'best_score': best_score,
            'trainings': len(trials) + len(rejections), 'llm_calls': calls, 'metric_calls': (1+len(trials))*len(rows),
            'trials': trials, 'training_summary': best_info, 'stop_reason': stop_reason}
        if rejections:
            metadata['training_rejections'] = rejections
        write_json(out/'summary.json', metadata)
        return OperatorResult(best_candidate, metadata,
                              None if best_candidate else stop_reason or
                              ('training_health_rejected' if rejections and not trials else 'no_improve_gain'))
