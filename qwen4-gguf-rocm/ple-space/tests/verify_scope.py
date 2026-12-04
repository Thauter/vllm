"""Validate instance-local Qwen4 PLE construction, actual buffer loader and op.

The custom operator uses vLLM's own forward context. This test runs in a
separate process and never modifies the vLLM constructor or embedding symbol.
"""
import json
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from gguf import GGUFReader, GGMLQuantizationType
from gguf.quants import dequantize

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from qwen4_ple.bridge.contracts.gguf_to_ple_scope import open_experimental_ple
from qwen4_ple.vllm_adapter import Qwen4PLEGather
from vllm.config import VllmConfig
from vllm.forward_context import set_forward_context
from vllm.models.qwen4_exp.amd import ple_layer as ple

def expect_error(fn, exception):
    try:
        fn()
    except exception:
        return
    raise AssertionError(f"expected {exception.__name__}")

def main(first, second, config_path):
    if not torch.cuda.is_available():
        raise RuntimeError("test requires ROCm")
    with open(config_path, encoding="utf-8") as source:
        config = SimpleNamespace(**json.load(source)["text_config"])
    original_factory = ple.PLEVocabParallelEmbedding
    original_class = ple.Qwen4ExpNGramEmbedding
    header = GGUFReader(first)
    def field(name):
        value = header.get_field("qwen4exp.ple." + name)
        if value is None:
            raise ValueError(name)
        return value.contents()
    sizes = field("head_vocab_sizes")
    offsets = field("head_offsets")
    multipliers = field("layer_multipliers")
    eos = field("eos_token_id")

    def fail_non_eager():
        with open_experimental_ple(first, second, Qwen4PLEGather):
            raise AssertionError("non-eager scope opened")
    def fail_tp():
        with open_experimental_ple(first, second, Qwen4PLEGather, enforce_eager=True, tensor_parallel_size=2):
            raise AssertionError("TP=2 scope opened")
    expect_error(fail_non_eager, ValueError)
    expect_error(fail_tp, ValueError)

    entered = threading.Event()
    release = threading.Event()
    result, failures = [], []
    def blocked_factory(*args, **kwargs):
        entered.set()
        if not release.wait(timeout=20):
            raise RuntimeError("test construction lock timed out")
        return Qwen4PLEGather(*args, **kwargs)
    try:
        with open_experimental_ple(first, second, blocked_factory, dtype=torch.float32,
                                   backend="gpu", batch_size=16, enforce_eager=True) as create:
            def build():
                try:
                    result.append(create(config, max_total_tokens=8, max_num_reqs=2,
                                         prefix="scope", layer_name="scope"))
                except Exception as exc:
                    failures.append(exc)
            thread = threading.Thread(target=build)
            thread.start()
            if not entered.wait(timeout=20):
                raise RuntimeError("test constructor did not reach factory")
            # The constructor in another thread is in flight; unrelated vLLM symbols stay unchanged.
            assert ple.PLEVocabParallelEmbedding is original_factory
            assert ple.Qwen4ExpNGramEmbedding is original_class
            release.set()
            thread.join(timeout=40)
            assert not thread.is_alive()
            if failures:
                raise failures[0]
            assert len(result) == 1
            model = result[0]
            assert isinstance(model, original_class)
            assert list(model.parameters()) == []
            assert model.ngram_heads_vocab_sizes.tolist() == sizes
            assert model.ngram_heads_offsets.tolist() == offsets
            assert model.layer_multipliers.tolist() == multipliers
            expect_error(lambda: model.load_weights([("ngram_embedding.shard_0.weight", torch.zeros(1))]), ValueError)
            expect_error(lambda: model.load_weights([("layer_multipliers", torch.zeros(3, dtype=torch.int64))]), ValueError)
            original_multipliers = model.layer_multipliers.clone()
            tampered = original_multipliers.clone()
            tampered[0] += 1
            invalid = [("layer_multipliers", tampered),
                       ("ngram_heads_offsets", model.ngram_heads_offsets.clone()),
                       ("ngram_heads_vocab_sizes", model.ngram_heads_vocab_sizes.clone())]
            expect_error(lambda: model.load_weights(invalid), ValueError)
            assert torch.equal(model.layer_multipliers, original_multipliers)
        expect_error(lambda: create(config, max_total_tokens=8, max_num_reqs=2,
                                    prefix="closed", layer_name="closed"), RuntimeError)
    finally:
        release.set()
    assert ple.PLEVocabParallelEmbedding is original_factory
    assert ple.Qwen4ExpNGramEmbedding is original_class

    model = model.to("cuda")
    tokens = torch.tensor([151644, 872, 198, eos, 9707], dtype=torch.long, device="cuda")
    starts = torch.tensor([0, 2, 5], dtype=torch.long, device="cuda")
    context = torch.full((2, 2), eos, dtype=torch.long, device="cuda")
    with patch("torch.cuda.is_current_stream_capturing", return_value=True):
        expect_error(lambda: model(tokens, starts, context), RuntimeError)
        expect_error(lambda: model(input_ids=tokens, query_start_loc=starts, ngram_context=context), RuntimeError)
    owner = ple.Qwen4ExpPLELayer.__new__(ple.Qwen4ExpPLELayer)
    torch.nn.Module.__init__(owner)
    owner.ple_embedding = model
    vllm_config = VllmConfig()
    vllm_config.compilation_config.static_forward_context["scope"] = owner
    with set_forward_context(None, vllm_config):
        output = model(tokens, starts, context).cpu()
    torch.cuda.synchronize()

    expected_ids = []
    for sequence in ([151644, 872], [198, eos, 9707]):
        segment = []
        for token in sequence:
            prev = segment[-1] if segment else eos
            prev2 = segment[-2] if len(segment) >= 2 else eos
            mixed2 = token * multipliers[0] ^ prev * multipliers[1]
            mixed3 = mixed2 ^ prev2 * multipliers[2]
            expected_ids.append(
                [mixed2 % sizes[i] + offsets[i] for i in range(8)]
                + [mixed3 % sizes[i] + offsets[i] for i in range(8, 16)]
            )
            segment = [] if token == eos else segment + [token]
    reader = GGUFReader(second)
    tensor = next(t for t in reader.tensors if t.name == "per_layer_token_embd.weight")
    rows = []
    for row_ids in expected_ids:
        decoded = [
            torch.from_numpy(dequantize(np.asarray(tensor.data[row], dtype=np.uint8).reshape(1, 72),
                                        GGMLQuantizationType.IQ4_NL).reshape(-1))
            for row in row_ids
        ]
        rows.append(torch.cat(decoded))
    torch.testing.assert_close(output, torch.stack(rows), rtol=0, atol=0)
    print("PASS: opt-in instance-local constructor, actual buffer loader and real vLLM op with 80 GGUF rows")
    print("PASS: other-thread symbols unchanged; TP/eager, graph capture, scope and loader errors rejected")
    print("Subset only; complete model construction, loading, runtime integration and inference remain unverified")

if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit("usage: verify_scope.py FIRST_GGUF SECOND_GGUF CONFIG")
    main(*sys.argv[1:])
