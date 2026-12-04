"""Probe actual vLLM GGUF expert placement with a single synthetic/real expert."""
import sys
import os
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
from vllm_gguf_plugin.quantization.params import (
    GGUFUninitializedWeightParameter,
    GGUFUninitializedWeightTypeParameter,
    _gguf_moe_weight_loader,
    _gguf_moe_weight_type_loader,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qwen4_text.atoms.read_gguf_records import read_gguf_records


def layer_stub():
    # Invoke unmodified vLLM RoutedExperts.weight_loader without building a model.
    layer = RoutedExperts.__new__(RoutedExperts)
    torch.nn.Module.__init__(layer)
    layer.quant_config = SimpleNamespace(get_name=lambda: "gguf")
    layer.quant_method = SimpleNamespace()
    layer.moe_config = SimpleNamespace(
        is_act_and_mul=True, tp_rank=0, num_experts=1, num_logical_experts=1,
        moe_parallel_config=SimpleNamespace(tp_size=1),
    )
    layer._map_global_expert_id_to_local_expert_id = lambda i: i
    layer.layer_name = "model.layers.0.mlp.experts"
    layer.expert_map_manager = SimpleNamespace(num_fused_shared_experts=0)
    layer.ckpt_gate_proj_name, layer.ckpt_up_proj_name, layer.ckpt_down_proj_name = "gate_proj", "up_proj", "down_proj"
    layer.lora_base_layer_prefix = ""
    layer.is_fused_checkpoint_transposed = False
    return layer


def load_pair(gate, up, quant_type=12):
    assert gate.dtype == torch.uint8 and up.shape == gate.shape
    layer = layer_stub()
    weight = GGUFUninitializedWeightParameter(requires_grad=False)
    weight.tensor_shape = (1, gate.shape[0] * 2, gate.shape[1])
    weight_type = GGUFUninitializedWeightTypeParameter(requires_grad=False)
    weight_type.weight_type = 0
    weight_type.shard_weight_type = {}
    weight_type.num_elements = 1
    weight.weight_loader = partial(_gguf_moe_weight_loader, layer, layer.weight_loader)
    weight_type.weight_loader = _gguf_moe_weight_type_loader
    layer.register_parameter("w13_weight", weight)
    layer.register_parameter("w13_weight_type", weight_type)
    stream = [(f"0.{name}.weight_type", torch.tensor(quant_type)) if is_type else (f"0.{name}.weight", value)
              for name, value in (("gate_proj", gate), ("up_proj", up)) for is_type in (True, False)]
    list(layer.load_weights(stream))
    assert weight_type.weight_type == quant_type
    assert weight_type.shard_weight_type == {"w1": quant_type, "w3": quant_type}
    assert torch.equal(weight.data[0], torch.cat((gate, up), dim=0))
    return weight


def load_down(value, quant_type):
    layer = layer_stub()
    weight = GGUFUninitializedWeightParameter(requires_grad=False)
    weight.tensor_shape = (1, value.shape[0], value.shape[1])
    weight_type = GGUFUninitializedWeightTypeParameter(requires_grad=False)
    weight_type.weight_type = 0
    weight_type.shard_weight_type = {}
    weight_type.num_elements = 1
    weight.weight_loader = partial(_gguf_moe_weight_loader, layer, layer.weight_loader)
    weight_type.weight_loader = _gguf_moe_weight_type_loader
    layer.register_parameter("w2_weight", weight)
    layer.register_parameter("w2_weight_type", weight_type)
    stream = [("0.down_proj.weight_type", torch.tensor(quant_type)),
              ("0.down_proj.weight", value)]
    list(layer.load_weights(stream))
    assert weight_type.weight_type == quant_type
    assert weight_type.shard_weight_type == {"w2": quant_type}
    assert torch.equal(weight.data[0], value)


def main():
    g = torch.arange(2 * 144, dtype=torch.int64).reshape(2, 144).to(torch.uint8)
    u = (g + 13).to(torch.uint8)
    load_pair(g, u)
    for quant_type, packed_width in ((12, 144), (13, 176), (14, 210)):
        load_down(torch.arange(2 * packed_width).reshape(2, packed_width).to(torch.uint8), quant_type)
    print("PASS unmodified vLLM RoutedExperts.load_weights and GGUF parameter loaders: synthetic")

    import gguf
    path = os.environ.get("QWEN4_GGUF_SHARD_1", (str(Path.home()) + "/.cache/huggingface/hub/"
            "models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/"
            "85a51187d937d87d799be9a10fa30732ee31432c/UD-Q4_K_XL/"
            "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"))
    reader = gguf.GGUFReader(path)
    selected = {t.name: t for t in reader.tensors if t.name in
                ("blk.0.ffn_gate_exps.weight", "blk.0.ffn_up_exps.weight")}
    gate, up = selected["blk.0.ffn_gate_exps.weight"], selected["blk.0.ffn_up_exps.weight"]
    assert gate.tensor_type.name == up.tensor_type.name == "Q4_K"
    g = torch.from_numpy(np.array(gate.data[17], copy=True))
    u = torch.from_numpy(np.array(up.data[17], copy=True))
    load_pair(g, u)
    down5 = next(t for t in reader.tensors if t.name == "blk.0.ffn_down_exps.weight")
    assert down5.tensor_type.name == "Q5_K"
    load_down(torch.from_numpy(np.array(down5.data[17], copy=True)), 13)
    print("PASS actual layer-0 expert-17 Q4_K gate/up and Q5_K down placement")
    q5 = {t.name: t for t in reader.tensors if t.name in
          ("blk.24.ffn_gate_exps.weight", "blk.24.ffn_up_exps.weight")}
    assert all(t.tensor_type.name == "Q5_K" for t in q5.values())
    g5 = torch.from_numpy(np.array(q5["blk.24.ffn_gate_exps.weight"].data[17], copy=True))
    u5 = torch.from_numpy(np.array(q5["blk.24.ffn_up_exps.weight"].data[17], copy=True))
    load_pair(g5, u5, 13)
    down6 = next(t for t in reader.tensors if t.name == "blk.24.ffn_down_exps.weight")
    assert down6.tensor_type.name == "Q6_K"
    load_down(torch.from_numpy(np.array(down6.data[17], copy=True)), 14)
    print("PASS actual layer-24 Q5_K gate/up and Q6_K down; no GPU kernel or HF-value proof")


if __name__ == "__main__":
    main()
