"""Check conversion of all real layer-0 Qwen4 GGUF GDN tensor layouts."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import gguf
import numpy as np
from qwen4_backbone.contracts.stream_to_checkpoint_layout import restore
from qwen4_backbone.contracts.tensor_to_name import map_weight
from vllm_gguf_plugin.weight_utils import gguf_quant_weights_iterator_multi


def main(shard: str, input_config: str) -> None:
    config = SimpleNamespace(
        **json.loads(Path(input_config).read_text())["text_config"]
    )
    reader = gguf.GGUFReader(shard)
    sources = {
        t.name.removeprefix("blk.0."): t
        for t in reader.tensors
        if t.name.startswith("blk.0.")
        and map_weight(t.name, config.layer_types)
        and "._gguf_" in map_weight(t.name, config.layer_types)
    }
    assert len(sources) == 6
    mapping = {t.name: map_weight(t.name, config.layer_types) for t in sources.values()}
    result = {
        name.rsplit(".linear_attn.", 1)[1]: value.numpy()
        for name, value in restore(
            gguf_quant_weights_iterator_multi([shard], mapping), config
        )
        if not name.endswith(".weight_type")
    }

    def tiled(weight, axis, width):
        moved = np.moveaxis(weight, axis, 0)
        slices = [moved[i * width : (i + 1) * width] for i in range(32)]
        return np.moveaxis(np.concatenate(slices[::2] + slices[1::2]), 0, axis)

    v_proj = result["in_proj_qkv.weight"][4096:]
    np.testing.assert_array_equal(
        result["in_proj_qkv.weight"][:4096], sources["attn_qkv_gate.weight"].data[:4096]
    )
    np.testing.assert_array_equal(
        tiled(v_proj, 0, 128), sources["attn_qkv_gate.weight"].data[4096:8192]
    )
    np.testing.assert_array_equal(
        tiled(result["in_proj_z.weight"], 0, 128),
        sources["attn_qkv_gate.weight"].data[8192:],
    )
    for i, key in enumerate(("in_proj_b.weight", "in_proj_a.weight")):
        np.testing.assert_array_equal(
            tiled(result[key], 0, 1),
            sources["ssm_beta_alpha.weight"].data[i * 32 : (i + 1) * 32],
        )
    np.testing.assert_array_equal(
        tiled(result["out_proj.weight"], 1, 136), sources["ssm_out.weight"].data
    )
    conv = result["conv1d.weight"][:, 0]
    np.testing.assert_array_equal(conv[:4096], sources["ssm_conv1d.weight"].data[:4096])
    np.testing.assert_array_equal(
        tiled(conv[4096:], 0, 128), sources["ssm_conv1d.weight"].data[4096:]
    )
    np.testing.assert_array_equal(
        tiled(result["dt_bias"], 0, 1), sources["ssm_dt.bias"].data
    )
    np.testing.assert_allclose(
        -np.exp(tiled(result["A_log"], 0, 1)),
        sources["ssm_a"].data,
        rtol=1e-6,
        atol=0.0,
    )
    print("PASS: Q8_0 and F32 layer-0 GDN conversion round trips")


if __name__ == "__main__":
    main(*sys.argv[1:])
