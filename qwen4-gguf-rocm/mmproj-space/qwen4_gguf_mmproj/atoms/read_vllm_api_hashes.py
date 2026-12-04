"""Hash vLLM source files whose vision APIs are used by this capability."""

import hashlib
import importlib.util
from pathlib import Path

_FILES = ("models/qwen4_exp/amd/model.py", "model_executor/models/qwen3_vl.py")


def read() -> dict[str, str]:
    spec = importlib.util.find_spec("vllm")
    if spec is None or spec.origin is None:
        raise RuntimeError("vLLM package is unavailable")
    root = Path(spec.origin).resolve().parent
    try:
        return {
            name: hashlib.sha256((root / name).read_bytes()).hexdigest()
            for name in _FILES
        }
    except OSError as error:
        raise RuntimeError("could not verify vLLM vision API files") from error
