"""Extract the tensor names from a local Hugging Face model index."""

import json
from pathlib import Path


def read(path: Path) -> frozenset[str]:
    with path.open(encoding="utf-8") as file:
        index = json.load(file)
    weights = index.get("weight_map")
    if not isinstance(weights, dict) or not weights:
        raise ValueError("Qwen4 checkpoint index has no weight map")
    return frozenset(weights)
