"""Handoff: prepared vision plan -> source identity check."""

from qwen4_gguf_mmproj.atoms.check_vision_source import verify


def check(plan):
    verify(plan["inventory"])
    return plan
