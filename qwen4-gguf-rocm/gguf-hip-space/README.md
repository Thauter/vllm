# Paired GGUF projections on ROCm

The patch targets vllm-gguf-plugin source commit
`497542d12327a67f806345438238ea702cadd824`. Apply
`paired-q8-and-lm-head.patch` in that checkout before building its ROCm wheel
for gfx1151. The tested package identifies itself as `0.0.5+pairedq8`.

Set `VLLM_GGUF_PAIRED_Q8=1` and `VLLM_GGUF_PAIRED_LM_HEAD=1` before launching
vLLM to select the two optimizations independently. The Q8 path applies to
eligible dense projections with two vectors. The Q6_K path applies to the
two-vector Qwen4 vocabulary projection with 248320 rows and 2048 columns.
The original backend handles the other shapes and expert projections.

The patch reuses each packed weight block for two independent accumulations.
Each output is written to its original token slot. The tested GPU output
matched the original BF16 output exactly for the selected projections and
for the fallback widths exercised at 1, 3, 4 and 8 vectors.

## Wider Qwen4 output projections

Apply `paired-q8-output-projection.patch` after `paired-q8-and-lm-head.patch`
and use the local wheel suffix `pairedq8.outputwide`. Set
`VLLM_GGUF_PAIRED_Q8_OUTPUT=1` to group vectors in pairs for Q8_0
projections with BF16 activations, 4,096 input columns, and 2,048 output rows
on gfx1151.
The grouped path covers three to six vectors, including speculative decode
batches with two or three requests. An odd tail uses the original one-vector
kernel. The two-vector switches can be set independently.
