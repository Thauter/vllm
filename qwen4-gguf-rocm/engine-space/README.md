# Qwen4 GGUF ROCm runner

`run.py` checks the official Qwen4 Hugging Face configuration and the path to
the first local GGUF shard. With an explicit index it checks the two-shard
inventory. With a prompt and tokenizer it uses vLLM's offline generation entry
point and selects the private `qwen4_gguf_rocm` loader. The loader preserves the
external GGUF plugin's default load format and requires eager execution, a
single ROCm GPU, and explicitly selected model assets.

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
ROCm wheel extensions. MTP inference is tracked separately.

## Verified image run

Include the mmproj-space package on PYTHONPATH for checkout testing, or
install the companion wheel. Pass both `--mmproj /path/to/mmproj-BF16.gguf`
and `--image /path/to/image.png` along with the prompt. For images, the
tokenizer directory also holds the official model's preprocessor, processor
and video preprocessor JSON files. The runner copies those files with the
matching tokenizer assets into its temporary model directory.

With the same Qwen4 GGUF and real BF16 projector, a 256×256 red and blue
image each yielded its own color for the same prompt. The model (including
vision) used 24.12 GiB on the AMD Radeon 8060S. The image path permits one
image per prompt, up to 256×256 pixels after preprocessing. Video and exact
equivalence to the official Qwen4 chat processor were outside this test.

## Verified speculative text run

Set `VLLM_USE_V2_MODEL_RUNNER=1` and add `--mtp` to the text command.
The current integration uses one draft token per step, drawn from the MTP
block in the same GGUF. For the 16-token greedy text test the verifier
accepted 7 of 8 draft proposals. The first eight output tokens matched the
non-MTP smoke test. This test establishes that speculative decoding ran;
it is not a throughput benchmark.

The same installed V2 engine was tested with the real mmproj and MTP
enabled together. It completed a text prompt and answered red and blue
for the two images. The verifier accepted 7/8, 4/4 and 0/2 draft proposals
respectively. Rejection falls back to the target output, so the correct
blue response still completes. The draft uses text embeddings and the
target's hidden states. The run used a 256-token context and disabled
prefix caching. Model loading, including vision and the draft, used
24.69 GiB; the KV cache uses additional memory.

## GPU-resident PLE

On a single ROCm GPU with sufficient memory, add `--ple-storage resident`
to the generation command. The loader validates and uploads the original
packed IQ4_NL table in bounded chunks. vLLM counts it when sizing the KV
cache. For the verified UD-Q4_K_XL snapshot this adds 10.73 GiB of GPU
memory. The table stays bound to the checkpoint loaded by that engine.
The default `--ple-storage disk` reads packed rows on demand and uses less
GPU memory. Both options use eager execution and the same GGUF decoder.

## ROCm decode graphs

Use `--decode-graphs --ple-storage resident` to enable full decode graphs on
the V2 Model Runner with a context limit of up to 1024 tokens. For longer
contexts, use the eager profile. vLLM schedules with the same request
and token budgets. Shapes eligible for a captured graph use replay. The
remaining batches use eager execution.

In Python, `open_engine(..., max_num_seqs=4, decode_graphs=True,
ple_storage="resident")` gives the vLLM scheduler four concurrent sequences.
The graph capture limit is independent of the request limit. Enabling graph
capture adds GPU memory for replay buffers.

## Long contexts

With an eager configuration, `--max-num-batched-tokens` sets the vLLM
scheduler's token budget per step independently of `--context-tokens`.
For example, a 4096-token batch budget can prefill a 16K context in chunks
and leaves the concurrent sequence setting independent. The smaller
workspace leaves more memory for KV cache.
