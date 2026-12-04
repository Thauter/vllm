"""Ensure a wheel-only Python module cannot enter the fork-source overlay."""
import importlib
import importlib.util
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from atoms.load_fork import load_source

with TemporaryDirectory() as temp:
    root = Path(temp)
    source = root / "source" / "vllm"
    native = root / "wheel" / "vllm"
    source.mkdir(parents=True)
    native.mkdir(parents=True)
    (source / "__init__.py").write_text("")
    (source / "fork_only.py").write_text("SOURCE = True\n")
    (native / "wheel_only.py").write_text("raise AssertionError('wheel Python leaked')\n")
    (native / "_C.abi3.so").touch()
    (native / "_rocm_C.abi3.so").touch()
    load_source(str(source), str(native))
    assert importlib.import_module("vllm.fork_only").SOURCE
    try:
        importlib.import_module("vllm.wheel_only")
    except ModuleNotFoundError as exc:
        assert exc.name == "vllm.wheel_only"
    else:
        raise AssertionError("wheel Python source was imported")
    spec = importlib.util.find_spec("vllm._C")
    assert spec is not None and Path(spec.origin) == native / "_C.abi3.so"
    print("PASS fork-only Python and wheel-only native extension routing")
