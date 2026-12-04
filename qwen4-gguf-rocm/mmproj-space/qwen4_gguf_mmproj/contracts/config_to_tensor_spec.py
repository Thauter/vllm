"""Handoff: expected Qwen4 vision config -> strict tensor specification."""

from qwen4_gguf_mmproj.atoms.build_vision_tensor_spec import build
from qwen4_gguf_mmproj.atoms.read_expected_vision_config import read


def get(config_path):
    config = read(config_path)
    return config, build(config)
