"""Exercise the fork's explicit PLE factory through the normal AMD core."""

import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qwen4_ple.bridge.contracts.gguf_to_ngram_factory import build
from qwen4_ple.vllm_adapter import Qwen4PLEGather
from vllm_gguf_plugin.quantization.config import GGUFConfig

from vllm.config import VllmConfig, set_current_vllm_config
from vllm.config.compilation import CompilationMode, CUDAGraphMode
from vllm.distributed.parallel_state import (
    destroy_distributed_environment,
    destroy_model_parallel,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm.forward_context import set_forward_context
from vllm.models.qwen4_exp.amd import model, ple_layer
from vllm.transformers_utils.configs.qwen4_exp import Qwen4ExpTextConfig


def main(first, second, config_path):
    with open(config_path, encoding="utf-8") as stream:
        config = json.load(stream)["text_config"]
    vc = VllmConfig()
    vc.compilation_config.mode = CompilationMode.NONE
    vc.compilation_config.cudagraph_mode = CUDAGraphMode.NONE
    vc.model_config = SimpleNamespace(
        dtype=torch.float32,
        is_moe=False,
        is_mm_prefix_lm=False,
        rswa_window=None,
        multimodal_config=None,
    )
    vc.scheduler_config.max_num_batched_tokens = 8
    vc.scheduler_config.max_num_seqs = 2
    vc.quant_config = GGUFConfig()
    factory = build(
        first, second, vc, Qwen4PLEGather, dtype=torch.float32, backend="gpu"
    )
    vc.quant_config.create_qwen4_ple_ngram = factory
    vc.parallel_config.tensor_parallel_size = 2
    try:
        factory()
        raise AssertionError("TP>1 must fail")
    except ValueError as error:
        assert "TP=1" in str(error)
    vc.parallel_config.tensor_parallel_size = 1
    vc.compilation_config.cudagraph_mode = CUDAGraphMode.FULL
    try:
        factory()
        raise AssertionError("graphs must fail")
    except ValueError as error:
        assert "eager" in str(error)
    vc.compilation_config.cudagraph_mode = CUDAGraphMode.NONE
    tiny_data = dict(config)
    tiny_data.update(
        hidden_size=64,
        num_attention_heads=1,
        num_key_value_heads=1,
        head_dim=64,
        num_hidden_layers=1,
        layer_types=["full_attention"],
        ple_layer_ids=[1],
        num_experts=0,
        intermediate_size=128,
        hc_count=2,
        hc_lowrank=8,
        max_position_embeddings=128,
        partial_rotary_factor=1.0,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 1.0,
        },
    )
    tiny = Qwen4ExpTextConfig(**tiny_data)
    tiny.indexer_n_heads = None
    vc.model_config.hf_text_config = tiny
    vc.model_config.max_model_len = 128
    symbols = (
        model.Qwen4ExpModel,
        model.Qwen4ExpDecoderLayer,
        ple_layer.Qwen4ExpPLELayer,
        ple_layer.Qwen4ExpNGramEmbedding,
    )
    with (
        tempfile.TemporaryDirectory(prefix="qwen4-ple-native-") as tmp,
        set_current_vllm_config(vc),
        torch.inference_mode(),
    ):
        try:
            init_distributed_environment(
                world_size=1,
                rank=0,
                local_rank=0,
                distributed_init_method="file://" + tmp + "/dist-init",
                backend="gloo",
            )
            initialize_model_parallel(
                tensor_model_parallel_size=1,
                pipeline_model_parallel_size=1,
                backend="gloo",
            )
            with torch.device("cuda"):
                core = model.Qwen4ExpModel(vllm_config=vc, prefix="native")
            assert type(core) is model.Qwen4ExpModel
            ngram = core.layers[0].ple.ple_embedding
            assert isinstance(ngram, ple_layer.Qwen4ExpNGramEmbedding)
            assert isinstance(ngram.ngram_embedding, Qwen4PLEGather)
            assert not list(ngram.ngram_embedding.parameters())
            checked = [
                (name, getattr(ngram, name).detach().clone())
                for name in (
                    "layer_multipliers",
                    "ngram_heads_offsets",
                    "ngram_heads_vocab_sizes",
                )
            ]
            assert ngram.load_weights(checked) == {name for name, _ in checked}
            checked[0][1][0] += 1
            try:
                ngram.load_weights(checked)
                raise AssertionError("incorrect hash multipliers must fail")
            except ValueError as error:
                assert "disagrees" in str(error)
            tokens = torch.tensor([151644, 872], dtype=torch.long, device="cuda")
            starts = torch.tensor([0, 2], dtype=torch.long, device="cuda")
            context = torch.full(
                (1, 2), int(config["eos_token_id"]), dtype=torch.long, device="cuda"
            )
            with set_forward_context(None, vc):
                output = ngram(tokens, starts, context)
            assert tuple(output.shape) == (2, 2048) and torch.isfinite(output).all()
        finally:
            destroy_model_parallel()
            destroy_distributed_environment()
    assert symbols == (
        model.Qwen4ExpModel,
        model.Qwen4ExpDecoderLayer,
        ple_layer.Qwen4ExpPLELayer,
        ple_layer.Qwen4ExpNGramEmbedding,
    )
    print("PASS normal fork core -> checked GGUF PLE factory -> real ROCm rows")
    print(
        "Full checkpoint loading, server generation, MTP and vision remain unverified"
    )


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit(
            "usage: verify_native_factory.py FIRST_GGUF SECOND_GGUF CONFIG"
        )
    main(*sys.argv[1:])
