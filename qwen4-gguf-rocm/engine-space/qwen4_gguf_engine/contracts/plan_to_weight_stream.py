"""Apply model-specific layout conversions to the GGUF plugin weight stream."""

from collections.abc import Iterator

import torch
from qwen4_backbone.contracts.stream_to_checkpoint_layout import restore
from qwen4_text.contracts.qwen4_adapter import Qwen4GGUFPrototype
from vllm_gguf_plugin.weight_utils import gguf_quant_weights_iterator_multi


def iter_weights(
    paths: tuple[str, ...], mapping: dict[str, str], model_config
) -> Iterator[tuple[str, torch.Tensor]]:
    packed = gguf_quant_weights_iterator_multi(list(paths), mapping)
    checkpoint = restore(packed, model_config.hf_config.get_text_config())
    yield from Qwen4GGUFPrototype().transform_weights(checkpoint, model_config)
