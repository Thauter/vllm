# Isolated Qwen4 GGUF adapter experiment

This is a fail-closed prototype for the locally built vLLM GGUF plugin. It is
not installed into Studio. Its process-local registry context restores the
upstream registry and class state on exit. It must not be used to start a model.
Default mode refuses even an inventory made solely of recognized tensors;
`fixture_only=True` is available only for explicit synthetic tests.

The mapper recognizes:

- F32 `blk.N.ffn_gate_inp.weight` -> HF router gate, with GGUF dimensions
  [hidden_size, num_experts].
- F32 `blk.N.ssm_norm.weight` -> HF linear-attention norm on a declared
  linear-attention layer, with dimensions [linear_value_head_dim].
- BF16 `blk.N.indexer.q_proj.weight` and `blk.N.indexer.k_proj.weight`,
  only on declared full-attention layers, with matching configured dimensions.
  They map to distinct temporary names; `transform_weights` pairs them,
  joins output rows, and yields the fused HF `index_qk_proj.weight`.
- Q4_K and Q5_K `blk.N.ffn_gate_exps.weight` and `ffn_up_exps.weight`
  map to per-expert gate/up streams with a matching quantization type. The
  unmodified vLLM RoutedExperts loader places gate in w1 and up in w3.
- Q4_K, Q5_K and Q6_K `blk.N.ffn_down_exps.weight` map to the
  per-expert down stream and the vLLM w2 loader.

Destination names must exist in the supplied pinned HF checkpoint index.
Metadata, names and small-data roundtrips are not full weight validation.
Local llama.cpp's Qwen converter excludes linear-attention norm from its
zero-centred +1 conversion and does not reorder that tensor. The installed
vLLM AMD model uses RMSNormGated with linear_value_head_dim. The same converter
splits the original indexer projection into BF16 Q and K rows; the installed
vLLM AMD indexer uses the fused projection. We have not compared their values
against the original HF safetensors weights.

Unknown tensor, wrong shape/type, missing subset tensor, duplicate
source/destination, incomplete or duplicated Q/K stream, and mmproj cause
errors. The real two-shard Q4_K_XL inventory has 912 tensors: 210 candidates
(40 router gates, 30 linear norms, 20 indexer Q/K parts and 120 expert gate/up/down
parts) and 702 unsupported. PLE, vision, MTP and other layouts remain unimplemented.

## Reproduce tests

Run each test in a fresh process with the fork Python source overlay and existing
wheel native libraries. This is **not** a compiled fork or proof of binary ABI
compatibility. See `../source-test-space/README.md`. The GGUF plugin itself is
an external editable installation; its loader and registry are not fork source.

```sh
FORK="$HOME/qwen4-vllm-gguf-space/vllm-fork-space"
NATIVE="$HOME/.unsloth/studio/engines/vllm/env-dbdae1a425b9474a9eb5b9646304360f/lib/python3.12/site-packages/vllm"
export PYTHONPATH="$HOME/.unsloth/llama.cpp/gguf-py"
export HSA_ENABLE_DXG_DETECTION=1 ROCPROFILER_REGISTER_ENABLED=0
export LD_LIBRARY_PATH="$HOME/.unsloth/studio/wsl-rocm-bridge/opt/rocm-wsl/lib"
for TEST in verify_adapter.py verify_indexer_adapter.py verify_expert_adapter.py verify_expert_loader_probe.py; do
  "$FORK/.venv/bin/python" "$FORK/qwen4-gguf-rocm/source-test-space/run.py" \
    --source-dir "$FORK/vllm" --native-dir "$NATIVE" \
    "$FORK/qwen4-gguf-rocm/text-space/tests/$TEST" || break
done
```

The tests default to this user's local Hugging Face cache; set
`QWEN4_GGUF_SHARD_1`, `QWEN4_GGUF_SHARD_2`, `QWEN4_MODEL_INDEX`, and
`QWEN4_CONFIG` to provide alternative paths. The source index and normalized
config defaults are under `$HOME/qwen4-vllm-gguf-space/mapping-space`.

`verify_adapter.py` exercises synthetic registry/error paths and rejects the
real 912-tensor inventory. `verify_indexer_adapter.py` compares synthetic Q/K
streams and selected real BF16 Q/K bytes. `verify_expert_adapter.py` checks
synthetic Q4_K/Q5_K gate/up and Q4_K/Q5_K/Q6_K down, plus small real expert
slices. `verify_expert_loader_probe.py` separately tests the current vLLM
`RoutedExperts.load_weights` implementation and GGUF parameter loader with
synthetic and selected real slices. The adapter and loader probes do not form
a full model load. No GPU kernel output, original HF value equivalence or model
inference is established by these checks.
