"""Run vision tests with the already initialized test-only vLLM source overlay."""

from pathlib import Path

import pytest
import vllm._C
import vllm._rocm_C

import vllm

print("VLLM SOURCE FILE:", vllm.__file__, flush=True)
print("VLLM NATIVE FILE:", vllm._C.__file__, flush=True)
print("VLLM ROCM FILE:", vllm._rocm_C.__file__, flush=True)

raise SystemExit(
    pytest.main(["-q", str(Path(__file__).with_name("test_mmproj_adapter.py"))])
)
