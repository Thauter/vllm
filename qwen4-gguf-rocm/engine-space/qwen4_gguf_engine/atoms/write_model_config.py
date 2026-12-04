"""Write a configuration into a caller-owned scratch directory."""

import json
from pathlib import Path


def write(value: dict, directory: Path) -> Path:
    with (directory / "config.json").open("x", encoding="utf-8") as file:
        json.dump(value, file)
    return directory
