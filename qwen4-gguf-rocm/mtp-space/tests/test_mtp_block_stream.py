# ruff: noqa: E402
"""Validate real GGUF MTP block conversion using fork's existing contracts."""

import importlib.util
import json
import sys
from pathlib import Path

import torch

root = Path(__file__).resolve().parents[2]
for space in ("mtp-space", "backbone-space", "text-space"):
    sys.path.insert(0, str(root / space))
from qwen4_mtp.contracts.gguf_to_mtp_block import run

from vllm.models.qwen4_exp.amd.mtp import _remap_mtp_weight_name


def main(model, config, index):
    with open(config, encoding="utf-8") as f:
        cfg = json.load(f)["text_config"]
    with open(index, encoding="utf-8") as f:
        names = set(json.load(f)["weight_map"])
    results = run(model, cfg, names)
    seen = dict(results)
    assert len(results) == len(seen)
    assert all(
        name.startswith("mtp.layers.0.")
        and "_gguf_" not in name
        and _remap_mtp_weight_name(name).startswith("model.layers.0.")
        for name in seen
    )
    for part in ("gate", "up", "down"):
        for i in range(cfg["num_experts"]):
            name = f"mtp.layers.0.mlp.experts.{i}.{part}_proj.weight"
            assert name in seen and seen[name].dtype == torch.uint8
        assert f"mtp.layers.0.mlp.experts.0.{part}_proj.weight_type" in seen
    prefix = "mtp.layers.0."
    assert prefix + "self_attn.indexer.index_qk_proj.weight" in seen
    for branch in ("attn", "mlp"):
        assert prefix + branch + "_hyper_connection.hc_norm.weight" in seen
        assert prefix + branch + "_hyper_connection.input_mix_weight_up.weight" in seen
        assert (
            prefix
            + branch
            + "_hyper_connection.input_mix_weight_down_block_inject.weight"
            in seen
        )
    # Exercise the unmodified real RoutedExperts and GGUF parameter loaders
    # for one real expert without allocating all draft experts again.
    probe_path = root / "text-space/tests/verify_expert_loader_probe.py"
    spec = importlib.util.spec_from_file_location("mtp_real_expert_probe", probe_path)
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    experts = prefix + "mlp.experts."
    gate = seen[experts + "17.gate_proj.weight"]
    up = seen[experts + "17.up_proj.weight"]
    down = seen[experts + "17.down_proj.weight"]
    qgate = int(seen[experts + "0.gate_proj.weight_type"].item())
    qup = int(seen[experts + "0.up_proj.weight_type"].item())
    qdown = int(seen[experts + "0.down_proj.weight_type"].item())
    assert qgate == qup == 13 and qdown == 13
    probe.load_pair(gate, up, qgate)
    probe.load_down(down, qdown)
    print("PASS: actual vLLM RoutedExperts placement for MTP expert 17")
    print(
        f"PASS: 24 real MTP records transformed into {len(results)} "
        "complete draft entries"
    )
    print("Full model loading and speculative inference remain unverified")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit("usage: test_mtp_block_stream.py GGUF CONFIG CHECKPOINT_INDEX")
    main(*sys.argv[1:])
