# Build and install the WSL ROCm wheels

The fork's Python source and the official vLLM native extensions can be built
into a local vLLM wheel. The companion wheel packages the Qwen4 GGUF loader
and the `qwen4-vllm-gguf` command.

Use the matching ROCm/PyTorch environment, Python 3.12 on x86-64, Ubuntu 24.04,
and a detached worktree at the fork commit to build. The reference is the
official `v0.30.0` ROCm 7.2.3 wheel. Its official wheel index identifies base
commit `ced6857afa0ea7b2e3f0846a62e1394e90f15607`. The downloaded base wheel
SHA-256 was `36a6d06f3d6c2253af04dafb92117741424208a13c18337f7477e0e0c00f6b8f`.
Its two core native extensions matched the previously tested environment.

Build the core from a prepared, isolated build environment containing matching
PyTorch and the pyproject build tools. With environment variables
`WHEEL_BASE` set to the downloaded official wheel,
`FORK_VERSION` set to `0.30.0+rocm723.thauter.<short-commit>`, and
`OUTPUT_DIR` set to an absolute output directory, run these commands from the
detached worktree:

```sh
VLLM_TARGET_DEVICE=rocm VLLM_USE_PRECOMPILED=1 \
VLLM_PRECOMPILED_WHEEL_LOCATION="$WHEEL_BASE" \
VLLM_VERSION_OVERRIDE="$FORK_VERSION" \
  uv build --wheel --no-build-isolation --out-dir "$OUTPUT_DIR"

uv build --wheel --out-dir "$OUTPUT_DIR" qwen4-gguf-rocm
```

Install both local wheels with `uv pip install --no-deps` inside a separate
venv that already contains the known ROCm 7.2.3 dependencies and the matching
`vllm-gguf-plugin` wheel. A standard vLLM wheel without ROCm libraries is not
a substitute for this dependency set. Repeat the engine-space tests before
using the built wheels with a new official vLLM release.

For installed-wheel inference, use `qwen4-vllm-gguf` with the same model,
index, tokenizer and prompt arguments documented in engine-space. The
source overlay and explicit PYTHONPATH are only needed when testing a
checkout. Keep the WSL DXG environment and single-process runner setting.

The WSL installation check used vLLM
`0.30.0+rocm723.thauter.1d2585012` and companion `0.1.0` in an
isolated environment. The installed command generated the same eight tokens
as the checkout text test. The installed libraries also returned red and
blue for the respective test images through the real mmproj. These checks
use the matching external GGUF plugin wheel and the prepared PyTorch/ROCm
dependencies. They test a local installation with the existing binary ABI.

The full text, image and MTP installation uses the vLLM wheel
`0.30.0+rocm723.thauter.4a780eb8c` and companion `0.2.0`. The matching
external GGUF plugin is `0.0.5`. The combined test in
`../engine-space/tests/verify_real_combined.py` ran from an installed
environment with no checkout on PYTHONPATH. It completed one text request
and two image requests, accepting 11 of 14 draft proposals across them.

SHA-256:

- vLLM wheel: `e0d78b9aea8b219033d9cb85e04cf31cd9aa356b930a8b8aa43d5972424d53fd`
- Companion wheel: `4670dc79a2d175de645716b1f2f590d0e4549786f1f2ed611a23cb40ed35dc31`
