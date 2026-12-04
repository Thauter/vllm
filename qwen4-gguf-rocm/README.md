# Experimental Qwen4 GGUF and ROCm work

This directory contains the local Qwen4 GGUF ROCm integration for this
vLLM fork. The engine runner has loaded the real UD-Q4_K_XL checkpoint and
generated text with one AMD Radeon 8060S in eager mode. It also loaded a
real mmproj and answered image questions. With V2 Model Runner, MTP
text generation runs against the draft block in the same GGUF. The runner
is separate from Studio.

The surrounding Git checkout is based on official vLLM v0.30.0
(ced6857afa0ea7b2e3f0846a62e1394e90f15607), on branch
thauter/qwen4-gguf-rocm, with the official repository configured as upstream.
The checkout retains Git history but uses partial clone: some historical Git
objects may require a network connection. The installed ROCm wheel reports
0.30.0+rocm723; several relevant Qwen4/vision files match this tag byte-for-byte,
but the complete wheel's originating commit was not established.

The GGUF plugin is a distinct upstream project; its tested source commit is
497542d12327a67f806345438238ea702cadd824. It must be built and version-tested
against the selected vLLM/PyTorch/ROCm combination. The wheel and virtual
environments are not checked into this repository.

Before incorporating a new official version, preserve and review local changes,
fetch upstream, merge the selected upstream tag or branch into a dedicated
update branch, resolve actual conflicts, and repeat compatibility, GPU numeric,
model and end-to-end tests. A merge or a matching package version alone does
not establish correctness. The v0.30.0 tag and upstream main share history but
the tag is not necessarily an ancestor of the current upstream main.

The test environment .venv in this checkout currently references an external
experimental environment and the installed Studio vLLM wheel; it does not prove
that this checkout has been built or installed. Do not deploy to Studio until a
matching build and complete model, MTP and multimodal tests pass.

See each capability's README for input, output, error behavior, evidence,
specific test commands and unfinished work.

The source-test-space runner can explicitly load this checkout's vLLM Python
modules while borrowing native extensions from the pinned ROCm wheel. The PLE
model-chain test passed in that overlay. This is not a build of the fork's
native extensions and is not full-model inference.

See engine-space/README.md for the real text smoke test and command.

A dry run of merging official v0.31.0 into the Qwen4 MTP commit 4a780eb8c
reported 13 file conflicts. Eleven were also present between the unmodified
official v0.30.0 and v0.31.0 tags. The fork adds conflicts in AMD PLE
construction and V2 draft-loader selection. The tested runtime stays on
v0.30.0 until those conflicts are resolved and the GPU tests pass.
