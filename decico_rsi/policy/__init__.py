"""Mutable, signed policy state (MetaRSI-v1 vertical + meta axes).

Each operator's proposal policy pi_i and the scheduler policy phi are named,
digested, versioned objects the loop revises from feedback. See state.py for
the contract and the Eq.27 acceptance (declared modification == actual one).
"""
from policy.state import (PolicyState, RevisionError, identity, MUTABLE,
                          RECIPE_DIMS, apply_declared_mod)
