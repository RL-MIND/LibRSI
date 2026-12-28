"""Shared replica scheduling with the native WebShop proposal schema."""
from librsi.alfworld.parallel import CompletionPool as SharedPool, validate as validate_replicas
from .patch_schema import response_format


class CompletionPool(SharedPool):
    def __init__(self, settings, model, timeout):
        if settings['action_max_tokens'] != 256 or settings['proposal_max_tokens'] != 8192:
            raise ValueError('WebShop action/proposal token budgets must remain 256/8192 across methods')
        super().__init__(settings, model, timeout, response_formatter=response_format)


def validate(config):
    settings = config.get('parallel_evaluation')
    if settings is None:
        return None
    if isinstance(settings, dict) and set(settings) == {'workers'}:
        if type(settings['workers']) is not int or not 1 <= settings['workers'] <= 8:
            raise ValueError('WebShop evaluation requires 1 to 8 workers')
        return settings
    return validate_replicas(config)


class SingleEndpointPool:
    """Concurrent episodes on one explicitly supplied, thread-safe HTTP endpoint."""
    def __init__(self, api_base, model, timeout):
        from .evaluation import OpenAICompletion
        self.actor = OpenAICompletion(api_base, model, timeout, max_output_tokens=256)
        self.proposer = OpenAICompletion(api_base, model, timeout, max_output_tokens=8192)
    def lane(self, index): return self.actor
    def __call__(self, *args, **kwargs): return self.proposer(*args, **kwargs)
    def check(self): return self.actor.check()
    def close(self):
        self.actor.close()
        self.proposer.close()


class SerializedPool:
    """Eight episode workers may share a local model's single request/response pipe.

    Serialize pipe transactions, not environment episodes; this is not GPU batching.
    """
    def __init__(self, client):
        import threading
        self.client = client
        self.lock = threading.Lock()
    def lane(self, index): return self
    def __call__(self, *args, **kwargs):
        with self.lock:
            return self.client(*args, **kwargs)
