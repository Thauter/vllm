"""Validate real HC and PLE mapping, tensor stream, and norm reversibility."""
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import gguf
import numpy as np
import torch
from gguf.quants import dequantize

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qwen4_text.atoms.map_hc import map_hc
from qwen4_text.atoms.map_hc_norm import map_hc_norm
from qwen4_text.atoms.map_final_hc import map_final_hc
from qwen4_text.atoms.map_ple import map_ple
from qwen4_text.contracts.qwen4_adapter import Qwen4GGUFPrototype
from vllm_gguf_plugin.weight_utils import gguf_quant_weights_iterator_multi

home = Path.home()
base = home / ".cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q4_K_XL"
root = Path(os.environ.get("QWEN4_EXPERIMENT_ROOT", home / "qwen4-vllm-gguf-space"))
config_path = os.environ.get("QWEN4_CONFIG", root / "mapping-space/normalized-config/config.json")
index_path = os.environ.get("QWEN4_MODEL_INDEX", root / "mapping-space/source-data/model.safetensors.index.json")
shards = [os.environ.get(f"QWEN4_GGUF_SHARD_{i}", str(base / f"Qwen4-35B-A3B-UD-Q4_K_XL-0000{i}-of-00002.gguf")) for i in (1, 2)]
config = json.load(open(config_path, encoding="utf-8"))["text_config"]
names = set(json.load(open(index_path, encoding="utf-8"))["weight_map"])
records, sources, name_map, targets = [], {}, {}, {}
for path in shards:
    for t in gguf.GGUFReader(path).tensors:
        record = {"name": t.name, "shape": [int(x) for x in t.shape], "type": t.tensor_type.name}
        choose = (t.name in ("blk.0.hc_attn_down_inject.weight", "blk.0.hc_attn_up.weight",
                              "output_hc_down.weight", "output_hc_up.weight", "output_hc_norm.weight")
                  or (t.name.startswith("blk.") and t.name.endswith((".hc_attn_norm.weight", ".hc_ffn_norm.weight")) and not t.name.startswith("blk.40."))
                  or t.name.startswith("blk.1.ple_"))
        if not choose:
            continue
        mapped = next((x for fn in (map_hc, map_hc_norm, map_final_hc, map_ple)
                       if (x := fn(record, config)) is not None), None)
        assert mapped is not None, record
        temporary, expected = mapped
        expected = (expected,) if isinstance(expected, str) else expected
        assert all(name in names for name in expected), (record, expected)
        name_map[t.name] = temporary
        sources[t.name] = t
        targets[t.name] = expected
assert len([n for n in sources if n.endswith((".hc_attn_norm.weight", ".hc_ffn_norm.weight"))]) == 80
assert len([n for n in sources if n.startswith("blk.1.ple_")]) == 6

class Config:
    def get_text_config(self): return SimpleNamespace(**config)

stream = gguf_quant_weights_iterator_multi(shards, name_map)
result = dict(Qwen4GGUFPrototype().transform_weights(stream, SimpleNamespace(hf_config=Config())))
for name, t in sources.items():
    if "_norm" in name:
        actual = result[targets[name][0]]
        reference = torch.from_numpy(np.array(t.data, copy=True))
        assert torch.equal(actual.bfloat16().float() + 1, reference), name
    elif "ple_conv" in name:
        actual = result[targets[name][0]]
        assert tuple(actual.shape) == (8192, 1, 4)
        assert np.array_equal(actual.squeeze(1).numpy(), t.data)
    elif name.endswith(("ple_key.weight", "ple_value.weight")):
        actual = result[targets[name][0]]
        assert actual.dtype == torch.bfloat16
        assert actual.contiguous().view(torch.uint16).numpy().tobytes() == t.data.tobytes()
    else:
        target = targets[name][0]
        if "down_inject" in name:
            target = target.replace("input_mix_weight_down.weight", "input_mix_weight_down_block_inject.weight")
        actual = result[target]
        reference = dequantize(t.data, t.tensor_type)
        np.testing.assert_array_equal(actual[:reference.shape[0]].numpy(), reference)
        assert not torch.count_nonzero(actual[reference.shape[0]:])
print(f"PASS {len(sources)} real HC/PLE tensors through plugin iterator and adapter", flush=True)
print("PASS all 80 trunk HC norms, final HC norm and 3 PLE norms preserve effective BF16 scale", flush=True)
print("No original HF comparison, full load or inference", flush=True)
