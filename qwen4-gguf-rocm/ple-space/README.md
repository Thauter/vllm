# Isolated Qwen4 GGUF PLE construction scope

Experimental, not installed into Studio or registered as a vLLM model.
The scope builds an instance-local subclass of the installed vLLM AMD
Qwen4ExpNGramEmbedding. It copies the constructor's globals for that subclass
and injects the caller's on-demand GGUF PLE factory there; no vLLM module
global, class, plugin registry or custom operator is monkeypatched.

The two GGUF headers are checked for Qwen4 split identity, matching shard name,
a single IQ4_NL PLE table, contiguous head ranges and expected dimensions.
Their file fingerprints are checked again immediately before construction.
The caller must pass the existing Qwen4PLEGather factory and opt in to TP=1
and eager mode. The factory must return a module tied to the second shard,
without dense parameters, with the expected dtype and embedding width.

The instance's actual vLLM load_weights method receives the three hash buffers
from GGUF metadata. The override rejects incomplete, duplicate, mismatched or
unsupported entries, and refuses dense table shards. The forward path rejects
GPU graph capture because synchronous file I/O and host ID transfer are not
graph-safe. Existing instances remain usable after the construction scope
closes; constructing new ones after closure is rejected.

The scope can return explicit private PLELayer, DecoderLayer, Qwen4ExpModel,
Qwen4ExpForCausalLM and Qwen4ExpForConditionalGeneration subclasses. The
compile-decorated model constructor is copied with only its captured original
initializer replaced by a private copy that references the private decoder.
The original functions, closures, classes, and module globals are unchanged.
The core constructor requires an explicit vLLM configuration with TP=1,
compilation disabled, and CUDA graphs disabled; it rejects other modes before
model allocation. Subclasses are only made available to the caller, and are
not registered globally.

A synthetic tiny one-layer core constructs on ROCm and reaches the private
GGUF gather with no dense PLE parameter table. A separate real PLE owner runs
its embedding custom operator on real GGUF rows. The causal and multimodal
classes are linked by private constructor references but have not been
constructed. Complete weight-loader integration, registration, inference,
MTP and image pipeline remain unverified. This implementation depends on the
inspected vLLM 0.30.0 closure layout and fails if that layout changes; it is
not a general version-independent plugin.
The bridge itself does not mutate vLLM global symbols. The tests run in isolated
processes and use vLLM's own forward-context APIs; the latter's concurrency
semantics are those of vLLM and are not independently certified here.
Shard fingerprints are consistency checks, not cryptographic identity or
transactional filesystem isolation.

The tests below use the fork's .venv with its current dependency .pth pointing
to the isolated runtime, which resolves vLLM 0.30.0+rocm723 from the installed
Studio wheel. They test the PLE source copied into this fork against that
wheel; they do not establish that this fork's vLLM source has been installed
or that an engine registered from the fork runs. To verify source integration,
build or install this fork with its matching compiled extensions, then repeat
the tests and confirm the imported vllm.__file__ points to the fork.

Reproduce on this WSL machine:

    WORK="$HOME/qwen4-vllm-gguf-space"
    FORK="$WORK/vllm-fork-space"
    MODEL="$HOME/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q4_K_XL"
    FIRST="$MODEL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
    SECOND="$MODEL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"
    CONFIG="$WORK/mapping-space/normalized-config/config.json"
    export HSA_ENABLE_DXG_DETECTION=1 ROCPROFILER_REGISTER_ENABLED=0 OMP_NUM_THREADS=4
    cd "$WORK"
    export LD_LIBRARY_PATH="$HOME/.unsloth/studio/wsl-rocm-bridge/opt/rocm-wsl/lib"
    "$FORK/.venv/bin/python" -c 'import vllm; print(vllm.__file__)'
    "$FORK/.venv/bin/python" "$FORK/qwen4-gguf-rocm/ple-space/tests/verify_scope.py" "$FIRST" "$SECOND" "$CONFIG"
    "$FORK/.venv/bin/python" "$FORK/qwen4-gguf-rocm/ple-space/tests/verify_model_chain.py" "$FIRST" "$SECOND" "$CONFIG"

The first compares 80 actual PLE rows to llama.cpp's reference decoder and
checks construction in one thread leaves the original vLLM symbols intact in
another, plus scope, input, graph-capture and loader failures. The second
constructs a synthetic one-layer vLLM core through the private decoder and PLE
chain, tests compile/graph/TP guards, and separately runs the real PLE owner
custom operator against GGUF rows.
Neither test loads all Qwen4 weights or generates a complete-model output.
