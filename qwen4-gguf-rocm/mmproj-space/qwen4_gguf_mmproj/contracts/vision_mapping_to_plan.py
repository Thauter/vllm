"""Handoff: checked vision mappings -> pre-initialization dense module list."""

from qwen4_gguf_mmproj.atoms.vision_dense_modules import modules
from qwen4_gguf_mmproj.contracts.checked_inventory_to_name_map import prepare_mapping


def prepare(path, config_path):
    inventory, mapping = prepare_mapping(path, config_path)
    return {
        "inventory": inventory,
        "mapping": mapping,
        "unquantized_modules": modules(inventory, mapping),
    }
