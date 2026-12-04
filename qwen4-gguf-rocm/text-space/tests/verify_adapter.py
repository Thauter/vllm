"""Exercise isolated Qwen4 plugin registration and fail-closed metadata maps."""
import json
import sys
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from gguf import GGUFWriter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qwen4_text.contracts.adapter_to_registry import register_adapter
from vllm_gguf_plugin.gguf_files import GGUFModelFiles
import vllm_gguf_plugin.weights_adapter as registry


class Config:
    model_type = "qwen4_exp"

    def __init__(self, hidden_size, experts, layers, head_dim, layer_types):
        self.text = SimpleNamespace(hidden_size=hidden_size, num_experts=experts,
                                    num_hidden_layers=layers, linear_value_head_dim=head_dim,
                                    layer_types=layer_types, indexer_n_heads=4,
                                    indexer_kv_heads=1, indexer_head_dim=128, moe_intermediate_size=512)

    def get_text_config(self):
        return self.text


def write_fixture(path, *, extra=False, invalid_shape=False, omit_norm=False):
    writer = GGUFWriter(str(path), "qwen4exp")
    writer.add_tensor("blk.0.ffn_gate_inp.weight",
                      np.zeros((4, 7 if invalid_shape else 8), dtype=np.float32))
    if not omit_norm:
        writer.add_tensor("blk.0.ssm_norm.weight", np.ones((2,), dtype=np.float32))
    if extra:
        writer.add_tensor("blk.0.unrecognized.weight", np.zeros((1,), dtype=np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def expect_error(fn, message):
    try:
        fn()
    except ValueError as error:
        assert message in str(error), str(error)
    else:
        raise AssertionError("unsafe mapping was accepted")


def main():
    router = "model.language_model.layers.0.mlp.gate.weight"
    norm = "model.language_model.layers.0.linear_attn.norm.weight"
    before = tuple(registry._ADAPTER_REGISTRY)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "valid.gguf"
        extra = Path(tmp) / "extra.gguf"
        invalid = Path(tmp) / "invalid.gguf"
        incomplete = Path(tmp) / "incomplete.gguf"
        write_fixture(path)
        write_fixture(extra, extra=True)
        write_fixture(invalid, invalid_shape=True)
        write_fixture(incomplete, omit_norm=True)
        config = SimpleNamespace(hf_config=Config(8, 4, 1, 2, ["linear_attention"]))
        with register_adapter({router, norm}, fixture_only=True) as adapter_class:
            assert registry.get_adapter_architecture(config.hf_config) == "Qwen4ExpForConditionalGeneration"
            adapter = registry.get_weights_adapter(config.hf_config)
            assert isinstance(adapter, adapter_class)
            result = adapter.build_name_map(GGUFModelFiles((str(path),)), config)
            assert result == {"blk.0.ffn_gate_inp.weight": router, "blk.0.ssm_norm.weight": norm}
            expect_error(lambda: adapter.build_name_map(GGUFModelFiles((str(extra),)), config), "unresolved 1/3")
            expect_error(lambda: adapter.build_name_map(GGUFModelFiles((str(invalid),)), config), "unresolved 1/2")
            expect_error(lambda: adapter.build_name_map(GGUFModelFiles((str(incomplete),)), config), "missing 1")
            expect_error(lambda: adapter.build_name_map(GGUFModelFiles((str(path),), mm_proj=str(extra)), config), "vision")
        assert tuple(registry._ADAPTER_REGISTRY) == before
        assert adapter_class.checkpoint_names is None and not adapter_class.fixture_only
        with register_adapter({router, norm}):
            no_fixture_adapter = registry.get_weights_adapter(config.hf_config)
            expect_error(lambda: no_fixture_adapter.build_name_map(GGUFModelFiles((str(path),)), config), "cannot certify")
        try:
            with register_adapter({router, norm}):
                raise RuntimeError("injected failure")
        except RuntimeError as error:
            assert str(error) == "injected failure"
        else:
            raise AssertionError("injected failure not propagated")
        assert tuple(registry._ADAPTER_REGISTRY) == before
    print("PASS: registration, router/norm metadata, unknown/invalid/missing rejection, exception restoration")

    root = os.environ.get("QWEN4_EXPERIMENT_ROOT", str(Path.home() / "qwen4-vllm-gguf-space"))
    with open(os.environ.get("QWEN4_MODEL_INDEX", root + "/mapping-space/source-data/model.safetensors.index.json"), encoding="utf-8") as f:
        names = set(json.load(f)["weight_map"])
    with open(os.environ.get("QWEN4_CONFIG", root + "/mapping-space/normalized-config/config.json"), encoding="utf-8") as f:
        real = json.load(f)["text_config"]
    base = (str(Path.home()) + "/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/"
            "snapshots/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q4_K_XL/"
            "Qwen4-35B-A3B-UD-Q4_K_XL-")
    shards = (os.environ.get("QWEN4_GGUF_SHARD_1", base + "00001-of-00002.gguf"),
              os.environ.get("QWEN4_GGUF_SHARD_2", base + "00002-of-00002.gguf"))
    config = SimpleNamespace(hf_config=Config(real["hidden_size"], real["num_experts"],
                             real["num_hidden_layers"], real["linear_value_head_dim"], real["layer_types"]))
    with register_adapter(names):
        adapter = registry.get_weights_adapter(config.hf_config)
        expect_error(lambda: adapter.build_name_map(GGUFModelFiles(shards), config), "unresolved 702/912")
    assert tuple(registry._ADAPTER_REGISTRY) == before
    print("PASS: real 912 tensor headers rejected; 702 unsupported, no weights loaded")


if __name__ == "__main__":
    main()
