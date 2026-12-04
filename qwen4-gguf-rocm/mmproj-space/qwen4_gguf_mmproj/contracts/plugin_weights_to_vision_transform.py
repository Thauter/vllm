"""Handoff: verified plugin vision weights -> checked temporal patch transform."""

from qwen4_gguf_mmproj.atoms.transform_vision_weights import transform
from qwen4_gguf_mmproj.contracts.plan_to_plugin_weight_stream import prepare


def iter_weights(path, config_path):
    inventory, mapping, weights = prepare(path, config_path)
    return transform(weights, inventory["tensors"], mapping)
