# Qwen4 GGUF MTP configuration checks

For an implicit Qwen4 GGUF MTP draft, the fork preserves the target's separate
HF config path and first GGUF shard path, while a separately specified draft
continues to use the ordinary upstream behavior. The opt-in draft loader format
`qwen4_gguf_rocm_mtp` can supply its prepared draft-specific GGUF quant config
without reusing or modifying the target config.

`tests/verify_config.py` passed under the fork-source overlay using an actual
normalized Qwen4 config and first GGUF shard. It checks implicit and explicit
config paths, model type, options, V2 width, preservation and
isolation of quantization settings, and rejection of missing required values.
It is configuration-only: it does not load model weights or run MTP decoding.
The V2 runner has opt-in draft-loader selection and validated Qwen4 HC width;
the text smoke run on WSL generated 16 tokens and accepted 7 of 8 draft
proposals. Use `VLLM_USE_V2_MODEL_RUNNER=1` for this path.

Run from WSL after setting `FORK`, `NATIVE`, `FIRST`, and `CONFIG` as in
`../ple-space/README.md`:

```sh
INDEX="$HOME/qwen4-vllm-gguf-space/mapping-space/source-data/model.safetensors.index.json"
"$FORK/.venv/bin/python" "$FORK/qwen4-gguf-rocm/source-test-space/run.py" \
  --source-dir "$FORK/vllm" --native-dir "$NATIVE" \
  "$FORK/qwen4-gguf-rocm/spec-space/tests/verify_config.py" \
  "$(dirname "$CONFIG")" "$FIRST" "$INDEX"
```
