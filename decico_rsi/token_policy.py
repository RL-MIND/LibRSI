"""Strip obsolete application token quotas from legacy configuration objects.

Usage counters and physical context/training lengths are deliberately retained.
No supported runtime policy may reinstall an input/output token quota.
"""

LEGACY_TOKEN_LIMIT_KEYS = frozenset({
    'max_tokens', 'max_new_tokens', 'max_output_tokens', 'max_prompt_tokens',
    'max_completion_tokens', 'max_output_tokens_per_call',
    'max_total_reserved_output_tokens', 'diagnostic_max_output_tokens',
    'gen_max_tokens',
})


def without_token_limits(value):
    if isinstance(value, dict):
        return {key: without_token_limits(item) for key, item in value.items()
                if key not in LEGACY_TOKEN_LIMIT_KEYS}
    if isinstance(value, list):
        return [without_token_limits(item) for item in value]
    return value
