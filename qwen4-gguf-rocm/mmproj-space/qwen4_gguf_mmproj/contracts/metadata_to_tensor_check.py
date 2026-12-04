"""Handoff: config-checked mmproj tensor descriptors -> strict shape/dtype check."""

from qwen4_gguf_mmproj.atoms.validate_vision_tensor_spec import validate
from qwen4_gguf_mmproj.contracts.header_to_vision_config_check import check


def check_tensors(path, config, specs):
    inventory = check(path, config)
    validate(inventory["tensors"], specs)
    return inventory
