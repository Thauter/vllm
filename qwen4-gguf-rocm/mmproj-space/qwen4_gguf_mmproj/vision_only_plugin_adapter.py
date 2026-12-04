"""Vision-only upstream plugin adapter; fails closed on any text backbone.

Not a complete Qwen4 adapter. Intended solely for isolated loader-hook tests.
"""

from vllm_gguf_plugin.weights_adapter.base import BaseGGUFWeightsAdapter

from qwen4_gguf_mmproj.contracts.backbone_to_vision_gate import (
    check as check_empty_backbone,
)
from qwen4_gguf_mmproj.contracts.checked_config_to_plugin_map import plan
from qwen4_gguf_mmproj.contracts.plugin_stream_to_checked_weights import apply


class Qwen4VisionOnlyAdapter(BaseGGUFWeightsAdapter):
    def __init__(self):
        self._prepared = None

    @classmethod
    def matches(cls, config):
        return getattr(config, "model_type", None) == "qwen4_exp"

    def build_name_map(self, files, model_config):
        self._prepared = None
        if not self.matches(model_config.hf_config):
            raise ValueError("this test adapter requires a Qwen4Exp config")
        check_empty_backbone(files.backbone)
        if files.mm_proj is None:
            raise ValueError("vision-only prototype requires mmproj")
        vision = getattr(model_config.hf_config, "vision_config", None)
        if vision is None:
            raise ValueError("Qwen4Exp config lacks vision_config")
        inventory, mapping = plan(files.mm_proj, vision)
        self._prepared = inventory, mapping
        return mapping

    def transform_weights(self, weights, model_config):
        if self._prepared is None:
            raise ValueError(
                "vision mapping must be prepared before transforming weights"
            )
        inventory, mapping = self._prepared
        return apply(weights, inventory, mapping)
