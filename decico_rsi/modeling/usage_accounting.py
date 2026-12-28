"""Keep known token counts as a lower bound when cancelled drafts lack usage."""
class TokenCounter:
    def __init__(self):
        self.known = 0
        self.unknown_calls = 0
    def add(self, usage):
        value = usage.get('completion_tokens')
        if value is None:
            self.unknown_calls += 1
            recovery = usage.get('generation_recovery') or {}
            observations = [recovery.get('current_attempt_usage') or {},
                            *[r.get('usage') or {} for r in recovery.get('discarded_drafts', [])]]
            value = sum(r['completion_tokens'] for r in observations
                        if type(r.get('completion_tokens')) is int and r['completion_tokens'] >= 0)
        if type(value) is not int or value < 0:
            raise ValueError('Invalid completion token count')
        self.known += value
        return value
    def record(self):
        return {'known_completion_tokens': self.known,
                'complete': self.unknown_calls == 0,
                'unknown_usage_calls': self.unknown_calls,
                'semantics': 'exact' if self.unknown_calls == 0 else 'lower_bound; cancelled draft usage remains unknown'}
