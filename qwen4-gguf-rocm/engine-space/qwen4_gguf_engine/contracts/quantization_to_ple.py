"""Supply a checked PLE factory to this GGUF model construction."""

from collections.abc import Iterator
from contextlib import contextmanager

from qwen4_ple.bridge.contracts.gguf_to_ngram_factory import build
from qwen4_ple.vllm_adapter import Qwen4PLEGather


@contextmanager
def configure(paths: tuple[str, str], vllm_config) -> Iterator[None]:
    quant = vllm_config.quant_config
    if hasattr(quant, "create_qwen4_ple_ngram"):
        raise ValueError("The quantization config already has a PLE factory")
    try:
        quant.create_qwen4_ple_ngram = build(
            paths[0],
            paths[1],
            vllm_config,
            Qwen4PLEGather,
            dtype=vllm_config.model_config.dtype,
            backend="gpu",
        )
        yield
    finally:
        if hasattr(quant, "create_qwen4_ple_ngram"):
            del quant.create_qwen4_ple_ngram
