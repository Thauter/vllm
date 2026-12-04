"""Handoff: expected config/specification -> strict mmproj inventory check."""

from qwen4_gguf_mmproj.contracts.config_to_tensor_spec import get
from qwen4_gguf_mmproj.contracts.metadata_to_tensor_check import check_tensors


def prepare(path, config_path):
    config, specs = get(config_path)
    return check_tensors(path, config, specs)
