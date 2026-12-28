"""Fixed WebShop Improve positives enter the shared SPIN multi-round controller."""
import sys
from librsi.alfworld import spin as shared
from .harness import initial, save
from .tasks import load, subset, verify_game
from .spin_backend import Backend, Services
from . import spin_samples


class WebShopSPIN(shared.ALFWorldSPIN):
    domain = 'webshop'

    def demonstrations(self, rows, context, services):
        return spin_samples.for_rows(services.demonstrations(), rows)


Operator = WebShopSPIN


def prepare(config, partition, data_root, pool):
    return shared.prepare(config, partition, data_root, pool, runtime=sys.modules[__name__])


def run(*args, **kwargs):
    return shared.run(*args, **kwargs, runtime=sys.modules[__name__])
