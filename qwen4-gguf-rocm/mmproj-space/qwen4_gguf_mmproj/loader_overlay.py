"""Optional process-local, thread-limited upstream loader routing for tests only.

Never modifies installed plugin files. Does not support asynchronous tasks that
change threads; no routing changes occur outside the owning Python thread.
"""

import threading
from contextlib import contextmanager

from vllm_gguf_plugin import loader

_LOCK = threading.Lock()


@contextmanager
def route_vision_only(adapter):
    if not _LOCK.acquire(blocking=False):
        raise RuntimeError("a process-local adapter overlay is already active")
    original = loader.get_weights_adapter
    owner = threading.get_ident()

    def select(config):
        if threading.get_ident() == owner and adapter.matches(config):
            return adapter
        return original(config)

    loader.get_weights_adapter = select
    try:
        yield
    finally:
        if loader.get_weights_adapter is not select:
            _LOCK.release()
            raise RuntimeError("plugin routing changed while the overlay was active")
        loader.get_weights_adapter = original
        _LOCK.release()
