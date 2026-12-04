# Opt-in Q5_K precision handoff

This isolated capability validates a Q5_K GGUF packed GPU tensor, then explicitly invokes the GGUF plugin's existing Triton Q5_K decoder and returns FP32. It does not patch global dispatch, change vLLM core or install a new kernel. The caller is responsible for obtaining and validating the tensor's quantization metadata from the source and selecting this path only when needed. Input is a contiguous GPU uint8 tensor shaped `(rows, width / 256 * 176)`, with width a positive multiple of 256. Invalid type, dtype, device, dimensions, output, missing backend or unsupported plugin version/signature raises rather than falling back.

The backend is an **unstable internal** plugin API, `vllm_gguf_plugin.triton.dequantize.k_quant.q5_k.ggml_dequantize_q5_k_triton`, verified with distribution version `0.0.5`, source commit `497542d12327a67f806345438238ea702cadd824` and this machine's WSL ROCm device. The version and function signature checks do not identify source changes that retain the same version; pin the plugin revision and rerun these tests when updating it. Existing kernels and dispatch are unchanged. Exact equality below is a result for tested inputs, not a guarantee on other devices, compiler versions or values. The plugin's launcher does not explicitly disable FMA.

Run in WSL using the fork environment and local llama.cpp reference:

```sh
export PYTHONPATH=/home/thauter/.unsloth/llama.cpp/gguf-py
export HSA_ENABLE_DXG_DETECTION=1 ROCPROFILER_REGISTER_ENABLED=0
export LD_LIBRARY_PATH=/home/thauter/.unsloth/studio/wsl-rocm-bridge/opt/rocm-wsl/lib
FORK=/home/thauter/qwen4-vllm-gguf-space/vllm-fork-space
NATIVE="$HOME/.unsloth/studio/engines/vllm/env-dbdae1a425b9474a9eb5b9646304360f/lib/python3.12/site-packages/vllm"
"$FORK/.venv/bin/python" "$FORK/qwen4-gguf-rocm/source-test-space/run.py" \
  --source-dir "$FORK/vllm" --native-dir "$NATIVE" \
  "$FORK/qwen4-gguf-rocm/precision-space/tests/verify.py"
```

The test compares 16 synthetic blocks and the actual layer-40 HC Q5_K tensor (260 × 8192) to the CPU gguf decoder, in FP32 and after BF16 conversion; it checks malformed requests and incompatible backend handling. It does not compare the original HF weights, load a vLLM model, implement MTP, or establish inference readiness or end-to-end accuracy/performance.

The source overlay uses fork Python code and compatible-looking wheel native libraries; it is a test arrangement, not a native fork build or ABI proof.
