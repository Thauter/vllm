"""Handoff: text stream -> checked vision stream, preserving namespaces."""

from qwen4_gguf_mmproj.atoms.chain_weight_streams import combine
from qwen4_gguf_mmproj.contracts.plan_to_source_check import check
from qwen4_gguf_mmproj.contracts.plan_to_vision_stream import stream


def compose(text_weights, plan):
    check(plan)
    return combine(text_weights, stream(plan))
