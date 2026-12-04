"""Exercise opt-in actual Qwen4 PLE owner construction without a dense table."""
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch
root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from qwen4_ple.vllm_adapter import Qwen4PLEGather
from qwen4_ple.bridge.contracts.gguf_to_ple_scope import open_experimental_ple
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.config.compilation import CompilationMode, CUDAGraphMode
from vllm.transformers_utils.configs.qwen4_exp import Qwen4ExpTextConfig
from vllm.forward_context import set_forward_context
from vllm.distributed.parallel_state import (
    init_distributed_environment, initialize_model_parallel,
    destroy_model_parallel, destroy_distributed_environment,
)
from vllm.models.qwen4_exp.amd import model as original_model, ple_layer

def main(first, second, config_path):
    with open(config_path, encoding="utf-8") as source:
        config = SimpleNamespace(**json.load(source)["text_config"])
    original_symbols = (
        ple_layer.Qwen4ExpNGramEmbedding, ple_layer.PLEVocabParallelEmbedding,
        original_model.Qwen4ExpPLELayer, original_model.Qwen4ExpDecoderLayer,
        original_model.Qwen4ExpModel, original_model.Qwen4ExpForCausalLM,
    )
    with open_experimental_ple(first, second, Qwen4PLEGather, dtype=torch.float32,
                               backend="gpu", enforce_eager=True) as create:
        classes = create.model_classes()
        # All paths point to private subclasses; the original classes and symbols remain untouched.
        assert issubclass(classes["ple"], ple_layer.Qwen4ExpPLELayer)
        assert issubclass(classes["decoder"], original_model.Qwen4ExpDecoderLayer)

        assert classes["decoder"].__init__.__globals__["Qwen4ExpPLELayer"] is classes["ple"]
        assert classes["causal"].__init__.__globals__["Qwen4ExpModel"] is classes["core"]
        assert classes["multimodal"].__init__.__globals__["Qwen4ExpForCausalLM"] is classes["causal"]

        for key, base in (("core", original_model.Qwen4ExpModel),
                          ("causal", original_model.Qwen4ExpForCausalLM),
                          ("multimodal", original_model.Qwen4ExpForConditionalGeneration)):
            assert issubclass(classes[key], base)

        config_value = VllmConfig()
        config_value.compilation_config.mode = CompilationMode.NONE
        config_value.compilation_config.cudagraph_mode = CUDAGraphMode.NONE
        config_value.model_config = SimpleNamespace(dtype=torch.float32, is_moe=False, is_mm_prefix_lm=False, rswa_window=None, multimodal_config=None)
        config_value.scheduler_config.max_num_batched_tokens = 8
        config_value.scheduler_config.max_num_seqs = 2
        with tempfile.TemporaryDirectory(prefix="qwen4-ple-owner-") as tmp:
            with set_current_vllm_config(config_value), torch.inference_mode():
                try:
                    init_distributed_environment(world_size=1, rank=0, local_rank=0,
                        distributed_init_method="file://" + tmp + "/dist-init", backend="gloo")
                    initialize_model_parallel(tensor_model_parallel_size=1, pipeline_model_parallel_size=1, backend="gloo")
                    # Synthetic one-layer config: actual PLE shard metadata, tiny
                    # attention and dense MLP. We do not load or run full weights.
                    tiny_data = vars(config).copy()
                    tiny_data.update(hidden_size=64, num_attention_heads=1,
                        num_key_value_heads=1, head_dim=64, num_hidden_layers=1,
                        layer_types=["full_attention"], ple_layer_ids=[1],
                        num_experts=0, intermediate_size=128,
                        hc_count=2, hc_lowrank=8, max_position_embeddings=128,
                        partial_rotary_factor=1.0,
                        rope_parameters={"rope_type": "default", "rope_theta": 10000.0,
                                         "partial_rotary_factor": 1.0})
                    tiny = Qwen4ExpTextConfig(**tiny_data)
                    tiny.indexer_n_heads = None
                    config_value.model_config.hf_text_config = tiny
                    config_value.model_config.max_model_len = 128
                    config_value.compilation_config.mode = CompilationMode.VLLM_COMPILE
                    try:
                        classes["core"](vllm_config=config_value, prefix="blocked")
                        raise AssertionError("compile must be rejected")
                    except ValueError as exc:
                        assert "eager" in str(exc)
                    finally:
                        config_value.compilation_config.mode = CompilationMode.NONE
                    config_value.compilation_config.cudagraph_mode = CUDAGraphMode.FULL
                    try:
                        classes["core"](vllm_config=config_value, prefix="blocked")
                        raise AssertionError("graphs must be rejected")
                    except ValueError as exc:
                        assert "eager" in str(exc)
                    finally:
                        config_value.compilation_config.cudagraph_mode = CUDAGraphMode.NONE
                    config_value.parallel_config.tensor_parallel_size = 2
                    try:
                        classes["core"](vllm_config=config_value, prefix="blocked")
                        raise AssertionError("TP > 1 must be rejected")
                    except ValueError as exc:
                        assert "TP=1" in str(exc)
                    finally:
                        config_value.parallel_config.tensor_parallel_size = 1
                    with torch.device("cuda"):
                        core = classes["core"](vllm_config=config_value, prefix="tiny")
                    assert isinstance(core.layers[0], classes["decoder"])
                    assert isinstance(core.layers[0].ple, classes["ple"])
                    assert isinstance(core.layers[0].ple.ple_embedding.ngram_embedding, Qwen4PLEGather)
                    assert not list(core.layers[0].ple.ple_embedding.ngram_embedding.parameters())
                    with torch.device("cuda"):
                        owner = classes["ple"](config, vllm_config=config_value, layer_idx=1,
                                               ple_dense_layer_id=0, prefix="chain.ple")
                    assert isinstance(owner.ple_embedding, ple_layer.Qwen4ExpNGramEmbedding)
                    assert isinstance(owner.ple_embedding.ngram_embedding, Qwen4PLEGather)
                    assert list(owner.ple_embedding.ngram_embedding.parameters()) == []
                    assert config_value.compilation_config.static_forward_context["chain.ple"] is owner
                    eos = int(config.eos_token_id)
                    tokens = torch.tensor([151644, 872], dtype=torch.long, device="cuda")
                    starts = torch.tensor([0, 2], dtype=torch.long, device="cuda")
                    context = torch.full((1, 2), eos, dtype=torch.long, device="cuda")
                    with set_forward_context(None, config_value):
                        output = owner.ple_embedding(tokens, starts, context)
                    assert tuple(output.shape) == (2, 2048) and torch.isfinite(output).all()
                finally:
                    destroy_model_parallel()
                    destroy_distributed_environment()
    assert original_symbols == (
        ple_layer.Qwen4ExpNGramEmbedding, ple_layer.PLEVocabParallelEmbedding,
        original_model.Qwen4ExpPLELayer, original_model.Qwen4ExpDecoderLayer,
        original_model.Qwen4ExpModel, original_model.Qwen4ExpForCausalLM,
    )
    print("PASS: tiny real vLLM core and private PLE chain; actual GGUF rows on ROCm; eager/TP guards")
    print("Full decoder/model/server weight loading and inference remain unverified")

if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit("usage: verify_model_chain.py FIRST_GGUF SECOND_GGUF CONFIG")
    main(*sys.argv[1:])
