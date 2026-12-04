"""Handoff: requested backbone files -> vision-only safety gate."""

from qwen4_gguf_mmproj.atoms.require_empty_backbone import require_empty


def check(paths):
    require_empty(paths)
