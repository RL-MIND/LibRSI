"""Cost-aware softmax-UCB bandit, identical mechanics to RSI-SWE.

The three hyperparameters (exploration bonus, softmax temperature, uniform
floor) are mutable scheduler policy fields (policy_state['scheduler']); the
Bandit is constructed with the scheduler slice, so the meta axis can revise
them without touching this code. Module constants are the seed values (kept so
policy.defaults can seed a PolicyState to byte-identical behaviour) and the
fallback when no slice is supplied.
"""
import math
import random

BONUS = 0.12          # exploration bonus coefficient
SOFTMAX_TEMP = 0.15   # softmax temperature
UNIFORM_FLOOR = 0.15  # uniform-mix floor coefficient


class Bandit:
    def __init__(self, names, state=None, scheduler=None):
        self.actions = {name: {'count': 0, 'mean_reward': 0.0} for name in names}
        if state:
            self.actions.update(state)
        s = scheduler or {}
        self.bonus = float(s.get('bandit_bonus', BONUS))
        self.softmax_temp = float(s.get('bandit_softmax_temp', SOFTMAX_TEMP))
        self.uniform_floor = float(s.get('bandit_uniform_floor', UNIFORM_FLOOR))

    @property
    def state(self):
        return self.actions

    def probabilities(self, eligible):
        total = sum(self.actions[name]['count'] for name in eligible)
        scores = {}
        for name in eligible:
            stats = self.actions[name]
            bonus = self.bonus * math.sqrt(
                math.log(total + 2) / (stats['count'] + 1))
            scores[name] = stats['mean_reward'] + bonus
        top = max(scores.values())
        temp = self.softmax_temp
        weights = {name: math.exp((score - top) / temp)
                   for name, score in scores.items()}
        norm = sum(weights.values())
        n = len(eligible)
        floor = self.uniform_floor
        return {name: floor / n + (1.0 - floor) * weights[name] / norm
                for name in eligible}

    def choose(self, seed, eligible):
        rng = random.Random(seed)
        probs = self.probabilities(eligible)
        draw = rng.random()
        cumulative = 0.0
        for name in sorted(eligible):
            cumulative += probs[name]
            if draw <= cumulative:
                return name, probs
        return sorted(eligible)[-1], probs

    def update(self, name, performance_gain, cost_units, cost_weight=0.002):
        reward = performance_gain - cost_weight * cost_units
        if not math.isfinite(reward):
            raise ValueError('non-finite reward')
        stats = self.actions[name]
        stats['count'] += 1
        stats['mean_reward'] += (reward - stats['mean_reward']) / stats['count']
        return reward
