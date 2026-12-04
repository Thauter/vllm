"""Read expected Qwen vision configuration as data from a named JSON file."""

import json


def read(path: str) -> dict:
    with open(path, encoding="utf-8") as source:
        data = json.load(source)
    vision = data.get("vision_config")
    if not isinstance(vision, dict):
        raise ValueError("expected a vision_config object")
    return vision
