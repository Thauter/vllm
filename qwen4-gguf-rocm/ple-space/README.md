# Isolated Qwen4 GGUF PLE construction scope

Experimental, not installed into Studio or registered as a vLLM model.
The fork's AMD Qwen4ExpNGramEmbedding accepts an explicit embedding factory;
the PLE layer obtains the owning NGram factory from its instance-local quant
config. A checked GGUF factory constructs an NGram subclass without copying
constructor globals; no vLLM global symbol, plugin registry or custom operator
is monkeypatched on this path.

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

The tests require the fork's PLE factory hook and therefore must load the fork
Python source; the installed vLLM wheel alone does not contain the hook. The
source-test-space runner below supplies wheel native extensions. This overlay
does not establish that the fork has been built, installed, or can serve the
full checkpoint.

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
    NATIVE="$HOME/.unsloth/studio/engines/vllm/env-dbdae1a425b9474a9eb5b9646304360f/lib/python3.12/site-packages/vllm"
    for TEST in verify_scope.py verify_model_chain.py verify_native_factory.py; do
      "$FORK/.venv/bin/python" "$FORK/qwen4-gguf-rocm/source-test-space/run.py" \
        --source-dir "$FORK/vllm" --native-dir "$NATIVE" \
        "$FORK/qwen4-gguf-rocm/ple-space/tests/$TEST" "$FIRST" "$SECOND" "$CONFIG"
    done

The first compares 80 actual PLE rows to llama.cpp's reference decoder and
checks construction in one thread leaves the original vLLM symbols intact in
another, plus scope, input, graph-capture and loader failures. The second
constructs a synthetic one-layer vLLM core through the private decoder and PLE
chain, tests compile/graph/TP guards, and separately runs the real PLE owner
custom operator against GGUF rows.
Neither test loads all Qwen4 weights or generates a complete-model output.


## Durable instance-local hook

The normal fork model reads `create_qwen4_ple_ngram` from the instance's quant
config, if supplied. The loader can install the checked factory before model
initialization:

```python
from qwen4_ple.bridge.contracts.gguf_to_ngram_factory import build
from qwen4_ple.vllm_adapter import Qwen4PLEGather

vllm_config.quant_config.create_qwen4_ple_ngram = build(
    first_shard, second_shard, vllm_config, Qwen4PLEGather,
    dtype=vllm_config.model_config.dtype, backend="gpu",
)
```

The ple-space directory must be on the Python import path. The hook requires
TP=1 and eager execution without graphs, checks shard fingerprints and metadata,
loads hash buffers from GGUF and rejects mismatching buffer loads. It supports
only the first validated PLE table. `verify_native_factory.py` constructs a
tiny ordinary fork Qwen4 core with an actual GGUF quant config and real PLE
rows on ROCm, checks the invalid hash and execution-mode paths, and confirms
no upstream model symbols were replaced. It does not load the full model or
run a server. The earlier private-class experiment remains separate.
