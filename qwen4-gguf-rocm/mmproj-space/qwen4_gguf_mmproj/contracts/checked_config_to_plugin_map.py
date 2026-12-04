"""Handoff: checked GGUF vision descriptors -> upstream plugin name mapping."""

from qwen4_gguf_mmproj.atoms.map_verified_vision_names import map_names
from qwen4_gguf_mmproj.contracts.config_object_to_checked_inventory import prepare


def plan(path, vision_config):
    inventory = prepare(path, vision_config)
    return inventory, map_names(inventory["tensors"])
