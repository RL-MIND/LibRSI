"""WebShop fixed positives; shared raw negatives and unchanged SPIN objective."""
from librsi.alfworld.spin_backend import Backend as SharedBackend, Services as SharedServices
from .dynmeanbo_backend import Services as WebShopServices
from .harness import initial
from . import spin_samples


class Backend(SharedBackend):
    domain = 'webshop'
    demonstration_api = spin_samples


class Services(SharedServices, WebShopServices):
    demonstration_api = spin_samples
    initial_harness = staticmethod(initial)
