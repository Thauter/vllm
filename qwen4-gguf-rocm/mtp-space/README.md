# Experimental Qwen4 GGUF MTP projection handoff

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

This is projection-only support, not a complete MTP adapter or proof of
speculative decoding. The other MTP tensors, full draft model, original HF
values and generation quality are unverified. The scope is deliberately
fail-closed and version dependent. No model binaries are included.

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
