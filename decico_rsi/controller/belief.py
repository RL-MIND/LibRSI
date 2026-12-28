"""Beta-Bernoulli statistics for completed, comparable improvement attempts."""
import random


def posterior(successes=0, failures=0):
    if any(type(x) is not int or x < 0 for x in (successes, failures)):
        raise ValueError("Belief counts must be nonnegative integers")
    alpha, beta = 1 + successes, 1 + failures
    return {"successes": successes, "failures": failures, "alpha": alpha,
            "beta": beta, "mean": alpha / (alpha + beta)}


def sample(actions, posteriors, seed):
    """Means are success estimates, not action-selection probabilities."""
    if not actions or len(set(actions)) != len(actions):
        raise ValueError("Expected distinct legal actions")
    rng = random.Random(seed)
    values = {action: rng.betavariate(posteriors[action]["alpha"],
                                    posteriors[action]["beta"]) for action in actions}
    return max(actions, key=values.__getitem__), values


def uniform(actions, seed):
    """Random-control policy over legal actions only, independent of posteriors."""
    if not actions or len(set(actions)) != len(actions):
        raise ValueError("Expected distinct legal actions")
    return random.Random(seed).choice(actions), {action: 1 / len(actions) for action in actions}
