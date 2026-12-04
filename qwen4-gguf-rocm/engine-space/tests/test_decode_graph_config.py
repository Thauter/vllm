"""Check that graph capture eligibility and scheduling capacity are independent."""

from types import SimpleNamespace

import pytest
from qwen4_gguf_engine.contracts.args_to_decode_graphs import enable

from vllm.config.compilation import CUDAGraphMode


def args_for(max_num_seqs, max_model_len=1024):
    return SimpleNamespace(
        max_num_seqs=max_num_seqs,
        max_model_len=max_model_len,
        max_num_batched_tokens=3072,
        enforce_eager=True,
        model_loader_extra_config={"ple_storage": "resident"},
        speculative_config={
            "num_speculative_tokens": 1,
            "draft_load_config": {"model_loader_extra_config": {}},
        },
    )


@pytest.mark.parametrize("slots", [1, 4, 16])
@pytest.mark.parametrize("context", [1024, 9216])
def test_decode_graphs_keep_vllm_scheduler_slots_and_prefill_budget(slots, context):
    args = args_for(slots, context)
    enable(args)

    assert args.max_num_seqs == slots
    assert args.max_num_batched_tokens == 3072
    assert args.compilation_config.cudagraph_mode == CUDAGraphMode.FULL_DECODE_ONLY
    assert max(args.compilation_config.cudagraph_capture_sizes) == min(slots, 4) * 2


def test_decode_graphs_reject_unverified_context_without_mutating_args():
    args = args_for(4, 9217)

    with pytest.raises(ValueError, match="9216"):
        enable(args)

    assert args.enforce_eager
    assert "decode_graphs" not in args.model_loader_extra_config


def test_prefill_budget_is_independent_of_context_and_request_count(tmp_path):
    from qwen4_gguf_engine.atoms.create_engine_args import create

    options = dict(
        load_format="gguf",
        context_tokens=32768,
        gpu_memory_utilization=0.45,
        tokenizer=None,
        max_num_seqs=4,
    )
    weights = tmp_path / "weights.gguf"
    configured = create(tmp_path, weights, max_num_batched_tokens=4096, **options)
    legacy = create(tmp_path, weights, **options)
    assert configured.max_model_len == legacy.max_model_len == 32768
    assert configured.max_num_seqs == legacy.max_num_seqs == 4
    assert configured.max_num_batched_tokens == 4096
    assert legacy.max_num_batched_tokens == 32768
