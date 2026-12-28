"""Native WebShop samples with the shared failure-group Thompson router."""
from librsi.alfworld.decico import ALFWorldDeciCo
from .learning_samples import samples


class WebShopDeciCo(ALFWorldDeciCo):
    method_name = 'decico_webshop_data'
    samples = staticmethod(samples)
