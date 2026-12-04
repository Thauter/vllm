"""Handoff: in-memory Qwen4 vision config -> checked GGUF inventory."""

from qwen4_gguf_mmproj.atoms.build_vision_tensor_spec import build
from qwen4_gguf_mmproj.contracts.metadata_to_tensor_check import check_tensors


def prepare(path, vision_config):
    config = (
        vision_config if isinstance(vision_config, dict) else vision_config.to_dict()
    )
    return check_tensors(path, config, build(config))
