# Experimental Qwen4 GGUF MTP draft

This capability reads the Qwen4 MTP projection from a GGUF shard and
produces four entries for vLLM: the type and packed weight for each of
mtp.fc_embedding and mtp.fc_hidden. It requires one MTP block at the
configured position, the expected tensor name, shape and Q5_K type, and a
complete matching iterator stream. Unsupported or incomplete data raises an
error before entries are returned.

The handoff splits blk.40.nextn.eh_proj.weight packed rows into block-aligned
halves; it does not dequantize and requantize the weight. Each Q5_K block
contains 256 values in 176 bytes. The namespaced qwen4_mtp package keeps
separate atoms and directed contracts; it does not register a model, patch
vLLM or alter the installed Studio environment.

The following tests passed on this machine against the installed vLLM
0.30.0+rocm723 wheel and GGUF plugin using the fork's .venv: synthetic and
real split/rejoin, invalid streams, real plugin iterator/name remapping, and
two real Q5_K quantized linear layers on ROCm. Against dequantized GPU
matmul, relative RMS errors were 0.00614 and 0.00595; cosine similarity
exceeded 0.99998. The packed real tensor round-tripped bit-for-bit
(SHA-256 b6a2e4cb6e748137133b4733ff804275362d178bdb613e0718082ccd6576a17f).

These projection tests alone do not prove speculative decoding. Later sections
describe additional decoder mappings and the isolated full draft load test.
Original HF values, full forward behavior, and generation quality remain
unverified. This capability is version dependent and includes no model
binaries.

Reproduce the wheel-backed tests in WSL:

    WORK="$HOME/qwen4-vllm-gguf-space"
    FORK="$WORK/vllm-fork-space"
    MODEL="$HOME/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
    CONFIG="$WORK/mapping-space/normalized-config/config.json"
    export HSA_ENABLE_DXG_DETECTION=1 ROCPROFILER_REGISTER_ENABLED=0 OMP_NUM_THREADS=4
    export LD_LIBRARY_PATH="$HOME/.unsloth/studio/wsl-rocm-bridge/opt/rocm-wsl/lib"
    cd "$WORK"
    for test in test_eh_projection.py test_plugin_projection.py test_vllm_quantized_linear.py; do
      "$FORK/.venv/bin/python" "$FORK/qwen4-gguf-rocm/mtp-space/tests/$test" "$MODEL" "$CONFIG"
    done

The fork environment currently discovers the installed wheel and upstream
GGUF plugin through the isolated runtime. Those tests do not establish a
built or installed fork. The separate source-test-space runner supports
testing Python fork source against existing wheel binaries; a passing overlay
is still not evidence of a matching build or full serving integration.

The final revised source overlay also passed both plugin and quantized-linear
tests, with vLLM Python modules selected from the fork and native extensions
from the installed wheel. From the same shell and variables above:

    NATIVE="$HOME/.unsloth/studio/engines/vllm/env-dbdae1a425b9474a9eb5b9646304360f/lib/python3.12/site-packages/vllm"
    for test in test_plugin_projection.py test_vllm_quantized_linear.py; do
      "$FORK/.venv/bin/python" "$FORK/qwen4-gguf-rocm/source-test-space/run.py" --source-dir "$FORK/vllm" --native-dir "$NATIVE" "$FORK/qwen4-gguf-rocm/mtp-space/tests/$test" "$MODEL" "$CONFIG"
    done

The source checkout currently lacks generated vllm._version and emits a
fallback version warning. The overlay is test-only, mixes fork Python with
wheel native extensions, and is not an ABI compatibility or deployment proof.

## MTP norm and completeness subsets

The Qwen4 llama converter first renames pre_fc_norm_embedding and
pre_fc_norm_hidden to enorm and hnorm, then its inherited rule adds 1 to
names ending in norm.weight. vLLM GemmaRMSNorm adds 1 at execution, so the
GGUF-to-vLLM norm contract subtracts 1. It checks the single MTP block,
dimensions, F32 metadata and a complete finite, nonduplicate stream before
returning either tensor. With the real shard, the test loads both tensors
through the actual vLLM AutoWeightsLoader and compares GemmaRMSNorm to an
independent RMS calculation. This does not compare against original HF data.

The inventory audit recognizes all 30 tensor names in this particular
single-MTP-block model. It validates metadata for six head tensors and
requires the separate block-mapping contract for the other 24. Inventory
presence alone is not numerical verification. The future speculative-draft
contract always raises NotImplementedError: target/draft scheduler handoff
and full speculative outputs still need validation. It does not register or
invoke a scheduler.

Using the same environment and variables as above:

    "$FORK/.venv/bin/python" "$FORK/qwen4-gguf-rocm/mtp-space/tests/test_mtp_coverage.py" "$MODEL" "$CONFIG"
    "$FORK/.venv/bin/python" "$FORK/qwen4-gguf-rocm/source-test-space/run.py" --source-dir "$FORK/vllm" --native-dir "$NATIVE" "$FORK/qwen4-gguf-rocm/mtp-space/tests/test_mtp_norms.py" "$MODEL" "$CONFIG"

The norms test passed using fork Python source and installed wheel native
extensions; the norm reference calculation ran on CPU.

## MTP final hyperconnection mixer

The final mixer HC head has Q5_K down and up projections. The vLLM AMD
GatedResidual constructs its two ReplicatedLinear layers without a
quantization config, so the isolated handoff validates exact metadata and
plugin sidecars, dequantizes both matrices on ROCm to the requested floating
dtype, and reverses the F32 norm's converter offset. It rejects unsupported
types, dimensions, streams and device modes. The test loaded all three real
weights via vLLM AutoWeightsLoader into the actual GatedResidual, compared
independently dequantized gguf-py CPU row samples, and checked both linear
matmuls on ROCm.

    "$FORK/.venv/bin/python" "$FORK/qwen4-gguf-rocm/source-test-space/run.py" --source-dir "$FORK/vllm" --native-dir "$NATIVE" "$FORK/qwen4-gguf-rocm/mtp-space/tests/test_mtp_hc_head.py" "$MODEL" "$CONFIG"

This remains a final-mixer subset test. The full mixer pipeline, decoder,
speculative scheduling and generation are unverified.

## Engine integration

The V2 runner selects the same-GGUF draft loader and uses its own paged and
circular cache groups. The actual V2 text run produced 16 tokens with 7 of 8
draft proposals accepted. Its first eight tokens matched the non-MTP run.
Use `VLLM_USE_V2_MODEL_RUNNER=1`. The V1 runner reached target and draft
loading but the warmup failed because PLE inputs were unavailable.

## Complete draft loading prototype

The draft loader is an explicit opt-in class in qwen4_mtp.loader;
register() registers qwen4_gguf_rocm_mtp in the current process. It maps all
24 decoder tensors through the existing backbone and text transforms,
validates the pinned checkpoint index, consumes the complete plugin stream,
and emits 798 named decoder entries. The 6 nextn tensors use the separately
tested head conversions. Untied target token embedding and LM head tensors
are loaded into the draft independently; the proposer intends to share the
target modules later, which may temporarily use additional memory.

An isolated direct load passed using the actual vLLM Qwen4ExpMTP model on
ROCm with the real GGUF shard, fork Python source and existing wheel native
extensions. It checks the model load report covers its registered parameters.
A separate test checked actual RoutedExperts placement for one real MTP
expert. The full V2 text test separately verified draft proposals and
acceptance. The loader relies on the fork's narrow
MTP draft quantization passthrough and the installed GGUF plugin.

Using the variables and ROCm environment above:

    CONFIG_DIR="$WORK/mapping-space/normalized-config"
    INDEX="$WORK/mapping-space/source-data/model.safetensors.index.json"
    "$FORK/.venv/bin/python" "$FORK/qwen4-gguf-rocm/mtp-space/tests/test_mtp_block_map.py" "$MODEL" "$CONFIG" "$INDEX"
    "$FORK/.venv/bin/python" "$FORK/qwen4-gguf-rocm/source-test-space/run.py" --source-dir "$FORK/vllm" --native-dir "$NATIVE" "$FORK/qwen4-gguf-rocm/mtp-space/tests/test_mtp_block_stream.py" "$MODEL" "$CONFIG" "$INDEX"
    "$FORK/.venv/bin/python" "$FORK/qwen4-gguf-rocm/source-test-space/run.py" --source-dir "$FORK/vllm" --native-dir "$NATIVE" "$FORK/qwen4-gguf-rocm/mtp-space/tests/test_mtp_full_load.py" "$CONFIG_DIR" "$MODEL" "$INDEX"

These tests use the copied fork sources and wheel binary overlay, not a
self-built vLLM extension. They do not establish portability to other vLLM
versions, GGUF models or ROCm setups.
