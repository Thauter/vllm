"""Verify that the source overlay selects fork Python and wheel extensions."""
from pathlib import Path
import vllm
import vllm._C
import vllm._rocm_C

source = Path(vllm.__file__).resolve()
native = Path(vllm._C.__file__).resolve()
assert "vllm-fork-space" in source.parts
assert "site-packages" in native.parts
print("PASS fork Python", source, "and external native extension", native)
