"""Read a local JSON model configuration."""

import json
from pathlib import Path


def read(path: Path) -> dict:
    with path.open(encoding="utf-8") as file:
        value = json.load(file)
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object for the Qwen4 configuration")
    return value
