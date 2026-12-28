"""WebShop adapters for the shared Re-ReST, LLAMBO and DeciCo campaign loop."""
import sys

from librsi.alfworld import learning as native
from .campaign import Services as HarnessServices, bootstrap, paired_gate, ROOT
from .harness import initial, save
from .learning_samples import samples, validate_pool, failure_context, assisted_messages
from .tasks import load, subset, verify_game
from .parallel import validate as validate_parallel

bootstrap()


class WebShopReReST(native.ALFWorldReReST):
    domain = 'webshop'
    samples = staticmethod(samples)
    validate_pool = staticmethod(validate_pool)


class WebShopLLAMBO(native.ALFWorldLLAMBO):
    domain = 'webshop'


class Services(native.Services, HarnessServices):
    domain = 'webshop'
    domain_label = 'WebShop'
    sample_builder = staticmethod(samples)
    pool_validator = staticmethod(validate_pool)
    failure_builder = staticmethod(failure_context)
    message_assister = staticmethod(assisted_messages)
    replay_runner = HarnessServices.replay_runner
    training_configuration = staticmethod(WebShopReReST.training_config)

    @staticmethod
    def teacher_backend(**kwargs):
        from .learning_backend import Backend
        return Backend(**kwargs)


rerest_class = WebShopReReST
source_packages = ('librsi/alfworld', 'librsi/webshop')


def operator_types():
    from .decico import WebShopDeciCo
    from .toolgrad import WebShopToolGrad
    return {'rerest': WebShopReReST, 'llambo': WebShopLLAMBO, 'toolgrad': WebShopToolGrad,
            'decico_llambo': WebShopLLAMBO, 'decico': WebShopDeciCo}


def prepare(config, partition, data_root):
    return native.prepare(config, partition, data_root, runtime=sys.modules[__name__])


def learn(config, partition, data_root, output, **kwargs):
    unsupported = ('reuse_baseline', 'reuse_audit', 'resume_data', 'resume_round_audits')
    if any(kwargs.get(key) for key in unsupported):
        raise ValueError('WebShop learning currently supports fresh campaigns; ALFWorld recovery artifacts cannot be reused')
    return native.learn(config, partition, data_root, output, runtime=sys.modules[__name__], **kwargs)
