"""Pass the original JSON config into the Qwen4 identifier translator."""

from pathlib import Path

from ..atoms.normalize_model_config import normalize
from ..atoms.read_model_config import read


def run(path: Path) -> dict:
    return normalize(read(path))
