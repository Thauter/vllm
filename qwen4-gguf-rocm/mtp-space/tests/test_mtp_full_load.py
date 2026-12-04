# ruff: noqa: E402
"""Load the real full MTP draft in isolation; no model execution."""

import sys
import tempfile
from pathlib import Path

import torch

root = Path(__file__).resolve().parents[2]
for space in ("mtp-space", "backbone-space", "text-space"):
    sys.path.insert(0, str(root / space))
from qwen4_mtp.loader import Qwen4GGUFMTPDraftLoader, register
from vllm_gguf_plugin import register as register_gguf

from vllm.config import set_current_vllm_config
from vllm.distributed.parallel_state import (
    destroy_distributed_environment,
    destroy_model_parallel,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm.engine.arg_utils import EngineArgs
from vllm.model_executor.layers.linear import UnquantizedLinearMethod


def main(config_dir, model, index):
    register_gguf()
    register()
    spec = {
        "method": "mtp",
        "num_speculative_tokens": 1,
        "draft_load_config": {
            "load_format": "qwen4_gguf_rocm_mtp",
            "model_loader_extra_config": {"checkpoint_index": index},
        },
    }
    args = EngineArgs(
        model=config_dir,
        model_weights=model,
        hf_config_path=config_dir,
        tokenizer=config_dir,
        skip_tokenizer_init=True,
        config_format="hf",
        quantization="gguf",
        dtype="bfloat16",
        language_model_only=True,
        max_model_len=128,
        max_num_seqs=1,
        max_num_batched_tokens=128,
        enforce_eager=True,
        speculative_config=spec,
    )
    config = args.create_engine_config()
    draft_config = config.speculative_config.draft_model_config
    with (
        tempfile.TemporaryDirectory(prefix="qwen4-mtp-draft-") as tmp,
        set_current_vllm_config(config),
    ):
        try:
            init_distributed_environment(
                world_size=1,
                rank=0,
                local_rank=0,
                distributed_init_method="file://" + tmp + "/init",
                backend="gloo",
            )
            initialize_model_parallel(
                tensor_model_parallel_size=1,
                pipeline_model_parallel_size=1,
                backend="gloo",
            )
            loader = Qwen4GGUFMTPDraftLoader(
                config.speculative_config.draft_load_config
            )
            draft = loader.load_model(config, draft_config)
            block = draft.model.layers[0]
            assert isinstance(
                block.self_attn.indexer.index_qk_proj.quant_method,
                UnquantizedLinearMethod,
            )
            assert draft.model.fc_embedding.weight_type.weight_type == 13
            assert draft.model.fc_hidden.weight_type.weight_type == 13
            assert torch.isfinite(draft.model.pre_fc_norm_embedding.weight).all()
            assert torch.isfinite(
                draft.model.hyper_connection_mixer.hc_norm.weight
            ).all()
            print(
                "PASS: full real GGUF MTP draft model constructed and loaded via vLLM"
            )
            print(
                "No forward pass, target-module sharing, or speculative decode tested"
            )
        finally:
            destroy_model_parallel()
            destroy_distributed_environment()


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit(
            "usage: test_mtp_full_load.py CONFIG_DIR FIRST_GGUF CHECKPOINT_INDEX"
        )
    main(*sys.argv[1:])
