"""Only forward-context storage becomes thread-local, before consumer imports.
Native create/set_forward_context and attention metadata construction unchanged.
"""

from contextvars import ContextVar
from contextlib import contextmanager


def patch(module):
    storage = ContextVar("one_d_forward_context", default=None)

    def get():
        value = storage.get()
        assert value is not None, "Forward context is not set in this thread"
        return value

    @contextmanager
    def override(value):
        token = storage.set(value)
        try:
            yield
        finally:
            storage.reset(token)

    module.get_forward_context = get
    module.is_forward_context_available = lambda: storage.get() is not None
    module.override_forward_context = override
