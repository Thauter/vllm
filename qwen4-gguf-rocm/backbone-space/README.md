# Qwen4 GGUF text backbone conversion

This capability translates direct attention, shared expert and embedding names,
and restores the gated delta attention layout that vLLM expects. For the tested
UD-Q4_K_XL model the recurrent projections are Q8_0. The conversion reverses
the GGUF converter's V-head tiling while retaining complete quantized blocks.
It also restores convolution layout, bias order and the logarithmic A
parameter. Unknown layouts and inconsistent packed shapes are rejected.

The weight stream uses the pinned GGUF plugin iterator. Its output feeds the
text adapter and the vLLM model loader. It does not select or start an engine.
The real-shard regression checks the converted data for all six layer-0 GDN
tensors against the original GGUF data. It checks transport and layout, not
end-to-end generation correctness.

Test: set PYTHONPATH to this space and run
`tests/verify_gdn_layout.py FIRST_GGUF_SHARD OFFICIAL_CONFIG_JSON`
with the verified ROCm dependency environment.
