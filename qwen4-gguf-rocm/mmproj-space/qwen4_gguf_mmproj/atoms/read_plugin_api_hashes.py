"""Hash the installed plugin APIs used by the isolated vision adapter."""

import hashlib
import importlib.util
from pathlib import Path

_FILES = (
    "weights_adapter/qwen3_5.py",
    "weight_utils.py",
    "weights_adapter/base.py",
    "loader.py",
)


def read() -> dict[str, str]:
    spec = importlib.util.find_spec("vllm_gguf_plugin")
    if spec is None or spec.origin is None:
        raise RuntimeError("GGUF plugin package is unavailable")
    root = Path(spec.origin).resolve().parent
    try:
        return {
            name: hashlib.sha256((root / name).read_bytes()).hexdigest()
            for name in _FILES
        }
    except OSError as error:
        raise RuntimeError("could not verify GGUF plugin API files") from error
