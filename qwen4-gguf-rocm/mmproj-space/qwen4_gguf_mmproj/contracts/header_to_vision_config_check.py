"""Handoff: mmproj metadata -> expected vision config check."""

from qwen4_gguf_mmproj.atoms.compare_vision_config import compare
from qwen4_gguf_mmproj.atoms.read_mmproj_header import inspect


def check(path, config):
    inventory = inspect(path)
    report = {
        "metadata": inventory["metadata"],
        "patch_tensors": [
            item
            for item in inventory["tensors"]
            if item["name"].startswith("v.patch_embd.")
        ],
    }
    issues = compare(report, config)
    if issues:
        raise ValueError("; ".join(issues))
    return inventory
