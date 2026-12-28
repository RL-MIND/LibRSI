"""Native WebShop evidence with shared owned-service and training lifecycles."""
from librsi.alfworld.dynmeanbo_backend import RemoteBackend as SharedBackend, Services as SharedServices
from librsi.alfworld.parallel_dynmeanbo_backend import ParallelBackend as SharedParallelBackend
from .campaign import Services as WebShopServices
from .evaluation import replay
from .learning_samples import validate_pool, failure_context, assisted_messages


class RemoteBackend(SharedBackend):
    domain = 'webshop'


class ParallelBackend(SharedParallelBackend):
    domain = 'webshop'


class Services(SharedServices, WebShopServices):
    sample_validator = staticmethod(validate_pool)
    failure_builder = staticmethod(failure_context)
    assistance_builder = staticmethod(assisted_messages)
    replay_runner = WebShopServices.replay_runner
