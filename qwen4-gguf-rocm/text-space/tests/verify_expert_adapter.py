"""Test isolated Q4_K adapter stream using plugin iterator and one real expert."""
import sys
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace

import gguf
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qwen4_text.contracts.qwen4_adapter import Qwen4GGUFPrototype
from qwen4_text.contracts.records_to_name_map import run as map_records
from vllm_gguf_plugin.weight_utils import gguf_quant_weights_iterator_multi


class Config:
    def __init__(self, width, experts, rows, layers=1):
        self.text = SimpleNamespace(hidden_size=width, num_experts=experts,
                                    num_hidden_layers=layers, linear_value_head_dim=2,
                                    layer_types=["linear_attention"] * layers, indexer_n_heads=4,
                                    indexer_kv_heads=1, indexer_head_dim=2,
                                    moe_intermediate_size=rows)

    def get_text_config(self):
        return self.text


def expect_error(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("invalid expert stream was accepted")


def main():
    adapter = Qwen4GGUFPrototype()
    config = {"hidden_size": 256, "num_experts": 2, "num_hidden_layers": 1,
              "linear_value_head_dim": 2, "layer_types": ["linear_attention"],
              "indexer_n_heads": 4, "indexer_kv_heads": 1, "indexer_head_dim": 2,
              "moe_intermediate_size": 256}
    prefix = "model.language_model.layers.0.mlp.experts."
    records = [
        {"name": "blk.0.ffn_gate_inp.weight", "shape": [256, 2], "type": "F32"},
        {"name": "blk.0.ssm_norm.weight", "shape": [2], "type": "F32"},
        {"name": "blk.0.ffn_gate_exps.weight", "shape": [256, 256, 2], "type": "Q4_K"},
        {"name": "blk.0.ffn_up_exps.weight", "shape": [256, 256, 2], "type": "Q4_K"},
        {"name": "blk.0.ffn_down_exps.weight", "shape": [256, 256, 2], "type": "Q6_K"},
    ]
    checkpoints = {"model.language_model.layers.0.mlp.gate.weight",
                   "model.language_model.layers.0.linear_attn.norm.weight",
                   prefix + "gate_up_proj", prefix + "down_proj"}
    mapped = map_records(records, config, checkpoints)
    expect_error(lambda: map_records(records[:-1], config, checkpoints))
    broken = [dict(r) for r in records]
    broken[-1]["type"] = "IQ4_NL"
    expect_error(lambda: map_records(broken, config, checkpoints))
    mismatch = [dict(r) for r in records]
    mismatch[3]["type"] = "Q5_K"
    expect_error(lambda: map_records(mismatch, config, checkpoints))

    rng = np.random.default_rng(42)
    gate = rng.integers(0, 256, size=(2, 256, 144), dtype=np.uint8)
    up = rng.integers(0, 256, size=(2, 256, 144), dtype=np.uint8)
    down = rng.integers(0, 256, size=(2, 256, 210), dtype=np.uint8)
    name_map = {records[i]["name"]: mapped[records[i]["name"]] for i in (2, 3, 4)}
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "experts.gguf"
        writer = gguf.GGUFWriter(str(path), "qwen4exp")
        writer.add_tensor(records[2]["name"], gate, raw_dtype=gguf.GGMLQuantizationType.Q4_K)
        writer.add_tensor(records[3]["name"], up, raw_dtype=gguf.GGMLQuantizationType.Q4_K)
        writer.add_tensor(records[4]["name"], down, raw_dtype=gguf.GGMLQuantizationType.Q6_K)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
        stream = gguf_quant_weights_iterator_multi([str(path)], name_map)
        out = list(adapter.transform_weights(stream, SimpleNamespace(hf_config=Config(256, 2, 256))))
    result = dict(out)
    assert int(result[prefix + "0.gate_proj.weight_type"].item()) == 12
    assert int(result[prefix + "0.up_proj.weight_type"].item()) == 12
    assert int(result[prefix + "0.down_proj.weight_type"].item()) == 14
    for i in range(2):
        assert np.array_equal(result[prefix + f"{i}.gate_proj.weight"].numpy(), gate[i])
        assert np.array_equal(result[prefix + f"{i}.up_proj.weight"].numpy(), up[i])
        assert np.array_equal(result[prefix + f"{i}.down_proj.weight"].numpy(), down[i])
    for quant, packed_bytes in ((gguf.GGMLQuantizationType.Q4_K, 144),
                                (gguf.GGMLQuantizationType.Q5_K, 176)):
        down_variant = rng.integers(0, 256, size=(2, 256, packed_bytes), dtype=np.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "expert-down.gguf"
            writer = gguf.GGUFWriter(str(path), "qwen4exp")
            writer.add_tensor(records[2]["name"], gate, raw_dtype=gguf.GGMLQuantizationType.Q4_K)
            writer.add_tensor(records[3]["name"], up, raw_dtype=gguf.GGMLQuantizationType.Q4_K)
            writer.add_tensor(records[4]["name"], down_variant, raw_dtype=quant)
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_tensors_to_file()
            writer.close()
            stream = gguf_quant_weights_iterator_multi([str(path)], name_map)
            variant = dict(adapter.transform_weights(stream, SimpleNamespace(hf_config=Config(256, 2, 256))))
        assert int(variant[prefix + "0.down_proj.weight_type"].item()) == int(quant)
        assert np.array_equal(variant[prefix + "1.down_proj.weight"].numpy(), down_variant[1])
    q = torch.from_numpy(gate)
    expect_error(lambda: list(adapter.transform_weights([(prefix+"0.gate_proj.weight", q)],
                          SimpleNamespace(hf_config=Config(256, 2, 256)))))
    q5_gate = rng.integers(0, 256, size=(2, 256, 176), dtype=np.uint8)
    q5_up = rng.integers(0, 256, size=(2, 256, 176), dtype=np.uint8)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "experts-q5.gguf"
        writer = gguf.GGUFWriter(str(path), "qwen4exp")
        writer.add_tensor(records[2]["name"], q5_gate, raw_dtype=gguf.GGMLQuantizationType.Q5_K)
        writer.add_tensor(records[3]["name"], q5_up, raw_dtype=gguf.GGMLQuantizationType.Q5_K)
        writer.add_tensor(records[4]["name"], down, raw_dtype=gguf.GGMLQuantizationType.Q6_K)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
        stream = gguf_quant_weights_iterator_multi([str(path)], name_map)
        q5_out = dict(adapter.transform_weights(stream, SimpleNamespace(hf_config=Config(256, 2, 256))))
    assert int(q5_out[prefix + "0.gate_proj.weight_type"].item()) == 13
    assert int(q5_out[prefix + "0.up_proj.weight_type"].item()) == 13
    for i in range(2):
        assert np.array_equal(q5_out[prefix + f"{i}.gate_proj.weight"].numpy(), q5_gate[i])
        assert np.array_equal(q5_out[prefix + f"{i}.up_proj.weight"].numpy(), q5_up[i])
        assert np.array_equal(q5_out[prefix + f"{i}.down_proj.weight"].numpy(), down[i])
    expect_error(lambda: list(adapter.transform_weights(
        [(prefix+"0.gate_proj.weight_type", torch.tensor(12.5))],
        SimpleNamespace(hf_config=Config(256, 2, 256)))))
    expect_error(lambda: list(adapter.transform_weights(
        [(prefix+"0.gate_proj.weight_type", torch.tensor(12)),
         (prefix+"0.up_proj.weight_type", torch.tensor(13))],
        SimpleNamespace(hf_config=Config(256, 2, 256)))))
    print("PASS synthetic gate/up and Q4_K/Q5_K/Q6_K down plugin streams; fail-closed checks")

    path = os.environ.get("QWEN4_GGUF_SHARD_1", (str(Path.home()) + "/.cache/huggingface/hub/"
            "models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/"
            "85a51187d937d87d799be9a10fa30732ee31432c/UD-Q4_K_XL/"
            "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"))
    reader = gguf.GGUFReader(path)
    tensors = {t.name: t for t in reader.tensors if t.name in name_map}
    real_gate = torch.from_numpy(np.array(tensors[records[2]["name"]].data[17:18], copy=True))
    real_up = torch.from_numpy(np.array(tensors[records[3]["name"]].data[17:18], copy=True))
    real_down = torch.from_numpy(np.array(tensors[records[4]["name"]].data[17:18], copy=True))
    inputs = [(prefix+"0.gate_proj.weight_type", torch.tensor(12)),
              (prefix+"0.gate_proj.weight", real_gate),
              (prefix+"0.up_proj.weight_type", torch.tensor(12)),
              (prefix+"0.up_proj.weight", real_up),
              (prefix+"0.down_proj.weight_type", torch.tensor(13)),
              (prefix+"0.down_proj.weight", real_down)]
    result = dict(adapter.transform_weights(inputs, SimpleNamespace(hf_config=Config(2048, 1, 512))))
    assert torch.equal(result[prefix+"0.gate_proj.weight"], real_gate[0])
    assert torch.equal(result[prefix+"0.up_proj.weight"], real_up[0])
    assert torch.equal(result[prefix+"0.down_proj.weight"], real_down[0])
    print("PASS real layer-0 expert-17 Q4_K gate/up and Q5_K down through adapter (fixture ID 0)")
    prefix24 = "model.language_model.layers.24.mlp.experts."
    q5_names = ["blk.24.ffn_gate_exps.weight", "blk.24.ffn_up_exps.weight", "blk.24.ffn_down_exps.weight"]
    q5_real = {t.name: t for t in reader.tensors if t.name in q5_names}
    assert all(q5_real[n].tensor_type.name == "Q5_K" for n in q5_names[:2])
    assert q5_real[q5_names[2]].tensor_type.name == "Q6_K"
    real_gate5 = torch.from_numpy(np.array(q5_real[q5_names[0]].data[17:18], copy=True))
    real_up5 = torch.from_numpy(np.array(q5_real[q5_names[1]].data[17:18], copy=True))
    real_down6 = torch.from_numpy(np.array(q5_real[q5_names[2]].data[17:18], copy=True))
    inputs5 = [(prefix24+"0.gate_proj.weight_type", torch.tensor(13)),
               (prefix24+"0.gate_proj.weight", real_gate5),
               (prefix24+"0.up_proj.weight_type", torch.tensor(13)),
               (prefix24+"0.up_proj.weight", real_up5),
               (prefix24+"0.down_proj.weight_type", torch.tensor(14)),
               (prefix24+"0.down_proj.weight", real_down6)]
    result5 = dict(adapter.transform_weights(inputs5, SimpleNamespace(hf_config=Config(2048, 1, 512, 25))))
    assert torch.equal(result5[prefix24+"0.gate_proj.weight"], real_gate5[0])
    assert torch.equal(result5[prefix24+"0.up_proj.weight"], real_up5[0])
    assert torch.equal(result5[prefix24+"0.down_proj.weight"], real_down6[0])
    print("PASS real layer-24 expert-17 Q5_K gate/up and Q6_K down through adapter (fixture ID 0)")


if __name__ == "__main__":
    main()
