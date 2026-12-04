# Compatibility preflight

From any working directory, run check.py with the candidate environment's
Python. It compares installed package metadata with the recorded experimental
baseline. Exit 0 means the versions match; exit 2 means missing or different
versions and requires validation. A difference is not proof of incompatibility.

A baseline match does not verify the GPU, compiled ROCm binary, model output,
MTP, vision, or the actual source checkout. Run the behavioral tests as well.
The current components are experimental and full Qwen4 GGUF inference has not
been demonstrated.

From the vLLM checkout, with its local test virtual environment prepared:

    .venv/bin/python qwen4-gguf-rocm/compat-space/tests/verify.py
    .venv/bin/python qwen4-gguf-rocm/compat-space/check.py
