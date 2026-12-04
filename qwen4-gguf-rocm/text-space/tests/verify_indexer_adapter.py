"""Test isolated adapter Q/K transformation with synthetic and real GGUF values."""
import sys
import os
from pathlib import Path
from types import SimpleNamespace

import gguf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qwen4_text.contracts.qwen4_adapter import Qwen4GGUFPrototype
from qwen4_text.contracts.record_to_indexer_part import run as map_part
from qwen4_text.contracts.records_to_name_map import run as map_records
from vllm_gguf_plugin.weight_utils import gguf_quant_weights_iterator_multi


class Config:
    def __init__(self, hidden, heads, kv_heads, dim, layers):
        self.text = SimpleNamespace(hidden_size=hidden, num_experts=256,
                                    num_hidden_layers=len(layers), linear_value_head_dim=128,
                                    layer_types=layers, indexer_n_heads=heads,
                                    indexer_kv_heads=kv_heads, indexer_head_dim=dim, moe_intermediate_size=512)

    def get_text_config(self):
        return self.text


def expect_error(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("invalid indexer stream was accepted")


def main():
    adapter = Qwen4GGUFPrototype()
    prefix = "model.language_model.layers.0.self_attn.indexer."
    q_name, k_name = prefix + "_gguf_q_part.weight", prefix + "_gguf_k_part.weight"
    synthetic_config = SimpleNamespace(hf_config=Config(8, 4, 1, 2, ["full_attention"]))
    model_data = {"hidden_size": 8, "num_experts": 4, "num_hidden_layers": 1,
                  "linear_value_head_dim": 2, "layer_types": ["full_attention"],
                  "indexer_n_heads": 4, "indexer_kv_heads": 1, "indexer_head_dim": 2,
                  "moe_intermediate_size": 512}
    metadata = [{"name": "blk.0.ffn_gate_inp.weight", "shape": [8, 4], "type": "F32"},
                {"name": "blk.0.indexer.q_proj.weight", "shape": [8, 8], "type": "BF16"},
                {"name": "blk.0.indexer.k_proj.weight", "shape": [8, 2], "type": "BF16"}]
    index = {"model.language_model.layers.0.mlp.gate.weight",
             prefix + "index_qk_proj.weight"}
    names = map_records(metadata, model_data, index)
    assert names[metadata[1]["name"]] == q_name and names[metadata[2]["name"]] == k_name
    expect_error(lambda: map_records(metadata[:-1], model_data, index))
    q = torch.arange(64, dtype=torch.float32).reshape(8, 8).to(torch.bfloat16)
    k = torch.arange(16, dtype=torch.float32).reshape(2, 8).to(torch.bfloat16)
    out = list(adapter.transform_weights([(k_name, k), (q_name, q)], synthetic_config))
    assert len(out) == 1 and out[0][0] == prefix + "index_qk_proj.weight"
    assert torch.equal(out[0][1], torch.cat([q, k]))
    expect_error(lambda: list(adapter.transform_weights([(q_name, q)], synthetic_config)))
    expect_error(lambda: list(adapter.transform_weights([(q_name, q), (q_name, q)], synthetic_config)))
    expect_error(lambda: list(adapter.transform_weights([(q_name, q.float()), (k_name, k)], synthetic_config)))
    expect_error(lambda: list(adapter.transform_weights([(prefix + "_gguf_x_part.weight", q)], synthetic_config)))
    print("PASS: synthetic indexer join, reverse ordering, missing/duplicate/dtype/unknown rejection")

    path = os.environ.get("QWEN4_GGUF_SHARD_1", (str(Path.home()) + "/.cache/huggingface/hub/"
            "models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/"
            "85a51187d937d87d799be9a10fa30732ee31432c/UD-Q4_K_XL/"
            "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"))
    config = {"hidden_size": 2048, "indexer_head_dim": 128,
              "indexer_n_heads": 4, "indexer_kv_heads": 1,
              "layer_types": ["linear_attention", "linear_attention", "linear_attention",
                              "full_attention"]}
    q_record = {"name": "blk.3.indexer.q_proj.weight", "type": "BF16", "shape": [2048, 512]}
    k_record = {"name": "blk.3.indexer.k_proj.weight", "type": "BF16", "shape": [2048, 128]}
    q_temp, q_target = map_part(q_record, config)
    k_temp, k_target = map_part(k_record, config)
    assert q_target == k_target
    names = {q_record["name"]: q_temp, k_record["name"]: k_temp}
    real_config = SimpleNamespace(hf_config=Config(2048, 4, 1, 128, config["layer_types"]))
    weights = gguf_quant_weights_iterator_multi([path], names)
    output = list(adapter.transform_weights(weights, real_config))
    assert len(output) == 1 and output[0][0] == q_target
    projection = output[0][1]
    assert projection.dtype == torch.bfloat16 and tuple(projection.shape) == (640, 2048)
    reader = gguf.GGUFReader(path)
    originals = {t.name: t.data.tobytes() for t in reader.tensors if t.name in names}
    q_bytes = projection[:512].contiguous().view(torch.uint16).numpy().tobytes()
    k_bytes = projection[512:].contiguous().view(torch.uint16).numpy().tobytes()
    assert q_bytes == originals[q_record["name"]] and k_bytes == originals[k_record["name"]]
    print("PASS: actual plugin iterator + adapter join preserves real Q/K BF16 bytes")


if __name__ == "__main__":
    main()
