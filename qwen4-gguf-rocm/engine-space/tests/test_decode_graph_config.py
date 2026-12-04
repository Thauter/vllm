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
def test_decode_graphs_keep_vllm_scheduler_slots_and_prefill_budget(slots):
    args = args_for(slots)
    enable(args)

    assert args.max_num_seqs == slots
    assert args.max_num_batched_tokens == 3072
    assert args.compilation_config.cudagraph_mode == CUDAGraphMode.FULL_DECODE_ONLY
    assert max(args.compilation_config.cudagraph_capture_sizes) == min(slots, 4) * 2


def test_decode_graphs_reject_unverified_context_without_mutating_args():
    args = args_for(4, 1025)

    with pytest.raises(ValueError, match="1024"):
        enable(args)

    assert args.enforce_eager
    assert "decode_graphs" not in args.model_loader_extra_config
