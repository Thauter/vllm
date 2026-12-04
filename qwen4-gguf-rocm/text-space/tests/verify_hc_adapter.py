"""Verify HC mapping and dequantization with synthetic and real GGUF data."""
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import gguf
import numpy as np
import torch
from gguf.quants import dequantize, quantize

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qwen4_text.atoms.map_hc import map_hc
from qwen4_text.contracts.hc_stream_to_weights import run
from qwen4_text.contracts.qwen4_adapter import Qwen4GGUFPrototype
from vllm_gguf_plugin.weight_utils import gguf_quant_weights_iterator_multi


def reject(action):
    try:
        action()
    except ValueError:
        return
    raise AssertionError("invalid HC request accepted")


def main():
    config = {"hidden_size": 256, "hc_count": 1, "hc_lowrank": 256,
              "num_hidden_layers": 1}
    records = [{"name": "blk.0.hc_attn_down_inject.weight", "shape": [256, 257], "type": "Q8_0"},
               {"name": "blk.0.hc_attn_up.weight", "shape": [256, 256], "type": "Q8_0"}]
    targets = [map_hc(record, config) for record in records]
    assert all(targets)
    assert map_hc(dict(records[0], type="Q4_K"), config) is None
    assert map_hc(dict(records[0], shape=[256, 256]), config) is None
    rng = np.random.default_rng(9)
    values = [rng.standard_normal((257, 256)).astype(np.float32),
              rng.standard_normal((256, 256)).astype(np.float32)]
    packed = [quantize(x, gguf.GGMLQuantizationType.Q8_0) for x in values]
    data = []
    for (temporary, _), matrix in zip(targets, packed):
        data.extend([(temporary.replace(".weight", ".weight_type"), torch.tensor(8)),
                     (temporary, torch.from_numpy(matrix.copy()))])
    output = dict(run(data, config))
    down = output["model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down_block_inject.weight"]
    up = output["model.language_model.layers.0.attn_hyper_connection.input_mix_weight_up.weight"]
    np.testing.assert_array_equal(down[:257].numpy(), dequantize(packed[0], gguf.GGMLQuantizationType.Q8_0))
    assert tuple(down.shape) == (272, 256) and not torch.count_nonzero(down[257:])
    np.testing.assert_array_equal(up.numpy(), dequantize(packed[1], gguf.GGMLQuantizationType.Q8_0))
    reject(lambda: list(run(data[:2], config)))
    reject(lambda: list(run([data[1], *data[2:]], config)))
    reject(lambda: list(run([data[0], data[0], *data[1:]], config)))
    reject(lambda: list(run([(data[0][0], torch.tensor(12)), *data[1:]], config)))
    print("PASS synthetic Q8 HC conversion, padding and malformed streams", flush=True)

    path = os.environ.get("QWEN4_GGUF_SHARD_1", str(Path.home()) +
          "/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/"
          "snapshots/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q4_K_XL/"
          "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf")
    reader = gguf.GGUFReader(path)
    tensor_names = ["blk.0.hc_attn_down_inject.weight", "blk.0.hc_attn_up.weight"]
    real = {t.name: t for t in reader.tensors if t.name in tensor_names}
    cfg = {"hidden_size": 2048, "hc_count": 4, "hc_lowrank": 256,
           "num_hidden_layers": 40, "num_experts": 256, "moe_intermediate_size": 512,
           "linear_value_head_dim": 128, "layer_types": ["linear_attention"] * 40,
           "indexer_n_heads": 4, "indexer_kv_heads": 1, "indexer_head_dim": 128}
    records = [{"name": name, "shape": [int(x) for x in real[name].shape],
                "type": real[name].tensor_type.name} for name in tensor_names]
    name_map = {record["name"]: map_hc(record, cfg)[0] for record in records}
    class Cfg:
        def get_text_config(self): return SimpleNamespace(**cfg)
    stream = gguf_quant_weights_iterator_multi([path], name_map)
    actual = dict(Qwen4GGUFPrototype().transform_weights(stream, SimpleNamespace(hf_config=Cfg())))
    for rec in records:
        name = rec["name"]
        target = ("model.language_model.layers.0.attn_hyper_connection." +
                  ("input_mix_weight_down_block_inject.weight" if "down_inject" in name
                   else "input_mix_weight_up.weight"))
        decoded = dequantize(real[name].data, real[name].tensor_type)
        np.testing.assert_array_equal(actual[target][:decoded.shape[0]].numpy(), decoded)
        assert not torch.count_nonzero(actual[target][decoded.shape[0]:])
    print("PASS real layer-0 Q8 HC projections through plugin iterator and adapter", flush=True)
    print("No original HF comparison or model inference", flush=True)


if __name__ == "__main__":
    main()
