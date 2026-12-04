# Fork-source test overlay

This is a test-only runner, not an install method or model-serving entry point.
It loads Python modules from a specified vLLM fork and resolves missing native
extensions from an explicitly selected wheel directory, without modifying
either source tree or the installed wheel. It refuses to switch if vLLM has
already been imported, or if required files are missing.

A passing test exercises fork Python code with existing precompiled wheel
binaries. It is not proof of an ABI-compatible build from fork source, and
cannot guarantee correctness after changing versions or native code. Use it
only in a separate test process after verifying that source and binary
versions are compatible; build and test the fork separately before deployment.

The native fallback is restricted to top-level extension modules with a Python
extension suffix in the selected wheel directory. Wheel Python files and wheel
subpackages are not importable through that fallback; missing fork Python
modules fail rather than silently using the wheel. The guard is checked by:

    .venv/bin/python qwen4-gguf-rocm/source-test-space/tests/verify_no_wheel_python.py

The clean checkout does not include build-generated `vllm/_version.py`. The
source overlay therefore emits upstream's missing commit hash warning and uses
`vllm.version`'s fallback version; installed wheel metadata is still present
and may report a different version. Do not treat package metadata as proof of
the source version or ABI compatibility.
