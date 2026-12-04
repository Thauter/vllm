"""Read installed package and interpreter versions; missing packages are None."""
from importlib import metadata
import platform

def read_versions() -> dict[str, str | None]:
    names = ("torch", "vllm", "transformers", "gguf", "vllm-gguf-plugin")
    result = {"python": platform.python_version(), "machine": platform.machine()}
    for name in names:
        try:
            result[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            result[name] = None
    return result
