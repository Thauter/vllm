"""Handoff: checked plugin vision stream -> fail-closed weight transform."""

from qwen4_gguf_mmproj.atoms.transform_vision_weights import transform


def apply(weights, inventory, mapping):
    return transform(weights, inventory["tensors"], mapping)
