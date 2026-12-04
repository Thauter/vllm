"""Temporarily register one prototype adapter in this experiment's process."""
from contextlib import contextmanager
from qwen4_text.contracts.qwen4_adapter import Qwen4GGUFPrototype

@contextmanager
def register_adapter(checkpoint_names, *, fixture_only=False):
    import vllm_gguf_plugin.weights_adapter as registry
    if not isinstance(checkpoint_names, (set, frozenset)):
        raise TypeError("checkpoint names must be a set")
    if type(fixture_only) is not bool:
        raise TypeError("fixture_only must be a bool")
    if Qwen4GGUFPrototype in registry._ADAPTER_REGISTRY:
        raise RuntimeError("Qwen4 prototype is already registered")
    Qwen4GGUFPrototype.checkpoint_names = frozenset(checkpoint_names)
    Qwen4GGUFPrototype.fixture_only = fixture_only
    registry._ADAPTER_REGISTRY.insert(0, Qwen4GGUFPrototype)
    try:
        yield Qwen4GGUFPrototype
    finally:
        registry._ADAPTER_REGISTRY.remove(Qwen4GGUFPrototype)
        Qwen4GGUFPrototype.checkpoint_names = None
        Qwen4GGUFPrototype.fixture_only = False
