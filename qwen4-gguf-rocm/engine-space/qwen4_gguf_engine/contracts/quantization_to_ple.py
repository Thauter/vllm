"""Supply a checked PLE factory to this GGUF model construction."""

from collections.abc import Iterator
from contextlib import contextmanager
from functools import partial

import torch
from qwen4_ple.bridge.contracts.gguf_to_ngram_factory import build
from qwen4_ple.vllm_adapter import Qwen4PLEGather


@contextmanager
def configure(
    paths: tuple[str, str],
    vllm_config,
    *,
    storage: str = "disk",
    decode_graphs: bool = False,
) -> Iterator[None]:
    quant = vllm_config.quant_config
    if hasattr(quant, "create_qwen4_ple_ngram"):
        raise ValueError("The quantization config already has a PLE factory")
    gather_factory = Qwen4PLEGather
    if storage == "resident":
        load_device = vllm_config.load_config.device or vllm_config.device_config.device
        gather_factory = partial(
            Qwen4PLEGather, resident_device=torch.device(load_device)
        )
    try:
        quant.create_qwen4_ple_ngram = build(
            paths[0],
            paths[1],
            vllm_config,
            gather_factory,
            dtype=vllm_config.model_config.dtype,
            backend="gpu",
            decode_graphs=decode_graphs,
        )
        yield
    finally:
        if hasattr(quant, "create_qwen4_ple_ngram"):
            del quant.create_qwen4_ple_ngram
