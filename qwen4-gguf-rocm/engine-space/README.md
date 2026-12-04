# Qwen4 GGUF ROCm text runner

`run.py` checks the official Qwen4 Hugging Face configuration and the path to
the first local GGUF shard. With an explicit index it checks the two-shard
inventory. With a prompt and tokenizer it uses vLLM's offline generation entry
point and selects the private `qwen4_gguf_rocm` loader. The loader preserves the
external GGUF plugin's default load format and requires eager execution, a
single ROCm GPU and text-only mode.

The compact PLE table is opened separately by the model's PLE factory. The
loader excludes the explicitly checked draft-block inventory when MTP is off.
Weights outside these cases must map to a recognized destination. Mapped
weights stream through the layout converters and vLLM's own weight loader.

Example invocation from the checkout, using matching ROCm dependencies:

```sh
CHECKOUT="$PWD"
EXTENSIONS="/absolute/path/to/rocm/site-packages/vllm"
EXPERIMENTS="$CHECKOUT/qwen4-gguf-rocm"
export PYTHONPATH="$EXPERIMENTS/engine-space:$EXPERIMENTS/backbone-space:$EXPERIMENTS/text-space:$EXPERIMENTS/ple-space:$EXPERIMENTS/mtp-space"
export VLLM_ENABLE_V1_MULTIPROCESSING=0 HF_HUB_OFFLINE=1
cd /tmp
"$CHECKOUT/.venv/bin/python" "$EXPERIMENTS/source-test-space/run.py" \
  --source-dir "$CHECKOUT/vllm" --native-dir "$EXTENSIONS" -- \
  "$EXPERIMENTS/engine-space/run.py" --hf-config /absolute/path/to/config.json \
  --gguf /absolute/path/to/first-shard.gguf \
  --checkpoint-index /absolute/path/to/model.safetensors.index.json
```

WSL uses the verified DXG environment described in the PLE README. The runner
uses the Hugging Face `tokenizer-compat` directory from the official model
revision when `--tokenizer` is passed. The configuration-only check resolved
the Qwen4 conditional-generation architecture and GGUF quantization with ROCm
on the Radeon 8060S. The source overlay uses existing native extensions.

## Verified text run

On the AMD Radeon 8060S in WSL, UD-Q4_K_XL snapshot
`85a51187d937d87d799be9a10fa30732ee31432c` loaded in single-GPU eager mode.
With the flags above plus `--tokenizer /absolute/path/to/tokenizer-compat
--prompt "The capital of France is" --max-tokens 8`, the completion was
` Paris. The capital of Spain is Madrid`. It used 22.9 GiB for model loading
and allocated 26.31 GiB for the KV cache with the default GPU utilization and
256-token context. The smoke test used fork Python code and the existing
ROCm wheel extensions. Image and MTP inference require separate validation.
