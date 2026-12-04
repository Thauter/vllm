# gfx1151 sparse QSA validation

The fork pads the QSA BF16 grouped-query tile to 16 rows on gfx1151 when its
logical size would otherwise be smaller. Masking preserves the output shape.
Other device architectures keep their upstream tile. This addresses a Triton
compiler diagnostic observed for a six-head group; the original kernel still
returned values in the observed test, so the diagnostic alone was not evidence
of incorrect output.

`tests/verify_gfx1151.py` compares synthetic paged BF16 attention with an
independent PyTorch implementation. Group sizes 1, 4, 6 and 12, split and
single paths, and fully masked selection passed on AMD 8060S; the largest
absolute difference in these samples was 0.015625. Selected upstream tests
`tp1_split64` and `tp4_split8` also passed. The tests use fork Python and wheel
native libraries under source-test-space; they do not show that the fork has
been built or validate a full Qwen4 checkpoint or application.

In the tested WSL setup, set `FORK` to the checkout and `NATIVE` to the pinned
vLLM wheel package; set the same ROCm environment variables documented in
`../ple-space/README.md`, then run:

```sh
for TEST in verify_gfx1151.py run_upstream.py; do
  "$FORK/.venv/bin/python" "$FORK/qwen4-gguf-rocm/source-test-space/run.py" \
    --source-dir "$FORK/vllm" --native-dir "$NATIVE" \
    "$FORK/qwen4-gguf-rocm/qsa-space/tests/$TEST"
done
```

The upstream test runner skips repo `conftest.py` because the isolated runtime
lacks `tblib`; the selected GPU tests use no repo fixture.
