"""Read mapped GGUF weights through the upstream plugin's iterator."""

from vllm_gguf_plugin.weight_utils import gguf_quant_weights_iterator


def iterate(path: str, name_map: dict):
    return gguf_quant_weights_iterator(path, name_map)
