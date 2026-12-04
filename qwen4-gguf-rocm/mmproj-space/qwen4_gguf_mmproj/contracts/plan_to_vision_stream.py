"""Handoff: checked plugin stream -> Qwen4 vision weight transform."""

from qwen4_gguf_mmproj.atoms.transform_vision_weights import transform
from qwen4_gguf_mmproj.contracts.checked_plan_to_plugin_stream import open_stream


def stream(plan):
    yield from transform(
        open_stream(plan), plan["inventory"]["tensors"], plan["mapping"]
    )
