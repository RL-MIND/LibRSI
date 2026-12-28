"""WebShop training uses the existing isolated model/GPU lifecycle."""
from librsi.alfworld.learning_backend import Backend as NativeBackend, claim_gpu


class Backend(NativeBackend):
    domain = 'webshop'
