"""Handoff: verified vision name mapping -> upstream GGUF weight iterator."""

from qwen4_gguf_mmproj.atoms.read_plugin_vision_weights import iterate
from qwen4_gguf_mmproj.contracts.checked_inventory_to_name_map import prepare_mapping


def prepare(path, config_path):
    inventory, mapping = prepare_mapping(path, config_path)
    return inventory, mapping, iterate(path, mapping)
