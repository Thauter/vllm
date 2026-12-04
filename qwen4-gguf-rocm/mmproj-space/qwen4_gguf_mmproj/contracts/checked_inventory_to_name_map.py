"""Handoff: strictly checked mmproj inventory -> upstream name mapping."""

from qwen4_gguf_mmproj.atoms.map_verified_vision_names import map_names
from qwen4_gguf_mmproj.contracts.spec_to_checked_inventory import prepare


def prepare_mapping(path, config_path):
    inventory = prepare(path, config_path)
    return inventory, map_names(inventory["tensors"])
