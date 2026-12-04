# Qwen4 GGUF vision capability — experimental

This capability checks Qwen4 GGUF mmproj vision metadata, maps verified tensor
names using the upstream GGUF plugin, and streams F32/BF16 weights with the
two temporal patch tensors joined into a Conv3d weight. It is separate from
upstream vLLM source and is not activated in Studio or vLLM.

Input: a GGUF mmproj path and a JSON path containing the expected
vision_config. Output: a checked inventory/name map or a lazy stream of
mapped vision tensors. The public functions are inspect_plan and
vision_weights in qwen4_gguf_mmproj.qwen4_mmproj_adapter. Unsupported metadata,
unknown/missing/duplicate names, mismatched shapes or dtypes, unrecognized
versions or plugin API hashes raise an exception. File errors propagate.
Weight streaming is not atomic: an error discovered late can follow earlier
yields; it must not be applied to a live model as a transactional update.

The process-local loader overlay and Qwen4VisionOnlyAdapter exercise actual
GGUFModelLoader hooks only when the text backbone is empty. Any nonempty
backbone is rejected before weights are read. This is deliberately not a full
Qwen4 adapter. The overlay is intended only for isolated, synchronous tests;
it changes Python routing for the owning thread until its context exits.

The capability fails closed outside the tested distributions: vLLM
0.30.0+rocm723, torch 2.12.0+git6bbd260, gguf 0.19.0 and
vllm-gguf-plugin 0.0.5, 0.0.5+pairedq8, or 0.0.5+pairedq8.outputwide. Two relevant vLLM vision API source files and four plugin API source files are checked
against upstream plugin commit 497542d12327a67f806345438238ea702cadd824.
Update the guard only after reviewing upstream API changes and rerunning the
compatibility tests. A matching version/hash is not proof of full inference
correctness or GPU binary compatibility.

The present proof covers a synthetic mmproj through the real plugin iterator,
strict rejected-input checks, and a scoped loader-hook test. An opt-in check
also verifies the real 334-tensor mmproj metadata against the supplied config.
The wider workspace contains separate, earlier vision-tower and image-processor
experiments; they are not automatically integrated by this component. Qwen4
text weights, PLE integration, full multimodal inference and production use
remain unverified.

## Tests

The current fork .venv delegates to the already prepared isolated vLLM wheel
and plugin; it is not yet a built copy of the vLLM source tree. Run from /tmp
so the unbuilt source checkout does not shadow that pinned wheel:

    REPO="$HOME/qwen4-vllm-gguf-space/vllm-fork-space"
    cd /tmp
    HF_HUB_OFFLINE=1 HSA_ENABLE_DXG_DETECTION=1 ROCPROFILER_REGISTER_ENABLED=0 \
      LD_LIBRARY_PATH="$HOME/.unsloth/studio/wsl-rocm-bridge/opt/rocm-wsl/lib" \
      PYTHONPATH="$REPO/qwen4-gguf-rocm/mmproj-space" \
      "$REPO/.venv/bin/python" -m pytest -q \
      "$REPO/qwen4-gguf-rocm/mmproj-space/tests/test_mmproj_adapter.py"

Expected: 6 passed, 1 skipped. To include the real local metadata check, set
QWEN4_MMPROJ and QWEN4_CONFIG to the relevant local files before that command;
the expected result is 7 passed. No model weights are downloaded by the tests.


## Fork-source test overlay

The following test-only runner imports vLLM Python modules from this fork and
loads the existing pinned wheel's compiled native extensions. It prints the
actual source and native file paths. It does not rebuild native code or install
the fork. Set QWEN4_MMPROJ and QWEN4_CONFIG to opt into the real 334-tensor
metadata check; without them it reports 6 passed and 1 skipped.

    REPO="$HOME/qwen4-vllm-gguf-space/vllm-fork-space"
    WHEEL_VLLM="$HOME/.unsloth/studio/engines/vllm/env-dbdae1a425b9474a9eb5b9646304360f/lib/python3.12/site-packages/vllm"
    cd /tmp
    HF_HUB_OFFLINE=1 HSA_ENABLE_DXG_DETECTION=1 ROCPROFILER_REGISTER_ENABLED=0 \
      LD_LIBRARY_PATH="$HOME/.unsloth/studio/wsl-rocm-bridge/opt/rocm-wsl/lib" \
      PYTHONPATH="$REPO/qwen4-gguf-rocm/mmproj-space" \
      "$REPO/.venv/bin/python" "$REPO/qwen4-gguf-rocm/source-test-space/run.py" \
      --source-dir "$REPO/vllm" --native-dir "$WHEEL_VLLM" \
      "$REPO/qwen4-gguf-rocm/mmproj-space/tests/run_source_overlay.py"

With the local real metadata variables set, this runner passed all seven tests.
The printed Python package path was the fork's vllm/__init__.py; _C.abi3.so and
_rocm_C.abi3.so were loaded from the pinned Studio wheel. Native binary
compatibility after later upstream changes must be assessed separately.

## Composing text and vision weights

The public integration API is qwen4_gguf_mmproj.integration:

    plan = prepare_vision(mmproj_path, config_path)
    # Before model construction, add plan["unquantized_modules"] to the
    # plugin GGUF quantization config's unquantized module exclusions.
    weights = combined_weights(text_weight_iterator, plan)

prepare_vision validates GGUF metadata and mapping without loading all weights,
and returns inventory, mapping, and dense-module exclusions. For the local
mmproj this identifies 110 dense linear modules. The combined iterator yields
text weights first (model.language_model.* or lm_head.*) and then vision weights
(model.visual.*). vision_weights(plan) exposes the vision stream separately.
Unexpected namespaces and a change to the source file's recorded size or
modification time fail with an exception. The stream is lazy and non-atomic:
consumers must discard any partially initialized model on error. Size and
timestamp checks are not cryptographic or transactional.

The source-overlay tests cover composition and rejection with synthetic inputs
and verify the real 334-tensor metadata; they do not load the entire text model
or prove end-to-end image inference. The fork uses Qwen3VLProcessor: its image
placeholder expansion formula matches the official Qwen4 processor, but the
Qwen4 processor also has custom chat tokenization and video handling. Those
paths are not established as equivalent by this test.
