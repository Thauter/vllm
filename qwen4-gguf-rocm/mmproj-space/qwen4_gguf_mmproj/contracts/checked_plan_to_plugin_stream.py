"""Handoff: source-checked vision plan -> upstream plugin weight iterator."""

from qwen4_gguf_mmproj.atoms.read_plugin_vision_weights import iterate
from qwen4_gguf_mmproj.contracts.plan_to_source_check import check


def open_stream(plan):
    checked = check(plan)
    return iterate(checked["inventory"]["path"], checked["mapping"])
