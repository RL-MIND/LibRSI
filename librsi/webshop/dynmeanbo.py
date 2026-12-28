"""DynMeanBO retains its shared Bayesian recipe search and Data/Model schedule."""
import sys
from librsi.alfworld import dynmeanbo as shared
from .harness import initial, save
from .tasks import load, subset, verify_game
from .learning_samples import samples, validate_pool
from .dynmeanbo_backend import Services, RemoteBackend, ParallelBackend


class WebShopDynMeanBO(shared.ALFWorldDynMeanBO):
    domain = 'webshop'


Operator = WebShopDynMeanBO


def prepare(config, partition, data_root):
    return shared.prepare(config, partition, data_root, runtime=sys.modules[__name__])


def data_round(context, services):
    result = shared.data_round(context, services, runtime=sys.modules[__name__])
    result.metadata['method'] = 'WebShop-native-verified-student-data'
    return result


def run(*args, **kwargs):
    return shared.run(*args, **kwargs, runtime=sys.modules[__name__])
