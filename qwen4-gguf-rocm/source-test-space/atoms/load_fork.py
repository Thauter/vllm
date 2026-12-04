"""Load fork Python code with explicitly supplied compatible native binaries."""
import importlib.abc
import importlib.machinery
import importlib.util
from pathlib import Path
import sys


class _WheelExtensionsOnly(importlib.abc.MetaPathFinder):
    """Resolve only top-level vLLM native extensions from the wheel directory."""

    def __init__(self, native: Path):
        self.native = native

    def find_spec(self, fullname, path=None, target=None):
        prefix = "vllm."
        if not fullname.startswith(prefix):
            return None
        name = fullname[len(prefix):]
        if not name.isidentifier():
            return None
        for suffix in importlib.machinery.EXTENSION_SUFFIXES:
            candidate = self.native / (name + suffix)
            if candidate.is_file():
                return importlib.util.spec_from_file_location(fullname, candidate)
        return None


def load_source(source_dir: str, native_dir: str) -> str:
    if "vllm" in sys.modules:
        raise RuntimeError("vllm is already imported; source selection is unsafe")
    source = Path(source_dir).resolve(strict=True)
    native = Path(native_dir).resolve(strict=True)
    if not (source / "__init__.py").is_file():
        raise ValueError("fork vllm source package is missing")
    if not list(native.glob("_C.*.so")) or not list(native.glob("_rocm_C.*.so")):
        raise ValueError("required ROCm wheel extensions are missing")
    spec = importlib.util.spec_from_file_location(
        "vllm", source / "__init__.py",
        submodule_search_locations=[str(source)],
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot prepare vllm import")
    module = importlib.util.module_from_spec(spec)
    finder = _WheelExtensionsOnly(native)
    sys.meta_path.append(finder)
    sys.modules["vllm"] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop("vllm", None)
        sys.meta_path.remove(finder)
        raise
    return str(source / "__init__.py")
