# Isolated Qwen4 GGUF adapter experiment

This is a fail-closed prototype for the locally built vLLM GGUF plugin. It is
not installed into Studio. Its process-local registry context restores the
upstream registry and class state on exit. It must not be used to start a model.
Default mode refuses even an inventory made solely of recognized tensors;
`fixture_only=True` is available only for explicit synthetic tests.

The importable adapter is `qwen4_text.contracts.qwen4_adapter.Qwen4GGUFPrototype`;
`qwen4_text` avoids cross-space `atoms` / `contracts` import collisions.
The mapper recognizes:

- Trunk HC down/inject and up projections: Q8_0/Q5_K are decoded via the CPU
  gguf reference for vLLM's unquantized linears; down/inject is padded with
  zero rows to a 16-row boundary. Final HC down/up are also decoded.
- Trunk/final HC and PLE norms: subtract the converter's +1 only when the
  result, cast to BF16 and used by the runtime's +1 norm, reproduces every
  original GGUF effective scale exactly. Otherwise reject.
- PLE BF16 key/value projections and F16 depthwise convolution; the latter
  restores the singleton convolution group axis removed by the converter.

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
errors. The two GGUF shards contain 912 tensors including MTP and a large PLE row
table. The isolated adapter remains fail-closed for unrecognized tensors; its
backbone mapping is not complete. PLE row table and hash loading, vision and
MTP are separate capabilities and are not enabled by this adapter.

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
for TEST in verify_adapter.py verify_indexer_adapter.py verify_expert_adapter.py verify_expert_loader_probe.py verify_mapping_rejections.py verify_hc_adapter.py verify_real_hc_ple.py; do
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

`verify_hc_adapter.py` tests a synthetic Q8 HC pair and real layer-0 HC
projections through the plugin iterator. `verify_real_hc_ple.py` checks 91
actual HC/PLE tensors including all 80 trunk norms, the final norm and three
PLE norms with exact effective BF16 scales. `verify_mapping_rejections.py`
checks invalid metadata, missing pairs, and non-reversible norms. This does not
prove equality with original HF weights or establish full model inference.
