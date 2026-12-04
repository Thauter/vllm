"""Isolated Qwen4 vision-only GGUF adapter prototype.

This is not registered as a vLLM plugin. It does not implement Qwen4 text/PLE,
image processing, full model loading or an atomic model update.
"""

from qwen4_gguf_mmproj.contracts.checked_inventory_to_name_map import prepare_mapping
from qwen4_gguf_mmproj.contracts.plugin_weights_to_vision_transform import iter_weights


def inspect_plan(mmproj_path: str, config_path: str):
    return prepare_mapping(mmproj_path, config_path)


def vision_weights(mmproj_path: str, config_path: str):
    return iter_weights(mmproj_path, config_path)
