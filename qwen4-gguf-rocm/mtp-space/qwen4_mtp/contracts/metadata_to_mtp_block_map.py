"""Translate and validate all non-nextn MTP records against checkpoint names."""

from gguf import GGMLQuantizationType
from qwen4_backbone.contracts.tensor_to_name import map_weight as backbone_name
from qwen4_text.contracts.record_to_down_expert import run as expert_down
from qwen4_text.contracts.record_to_expert_part import run as expert
from qwen4_text.contracts.record_to_hc import run as hc
from qwen4_text.contracts.record_to_hc_norm import run as hc_norm
from qwen4_text.contracts.record_to_indexer_part import run as indexer
from qwen4_text.contracts.record_to_router_gate import run as router

from qwen4_mtp.atoms.assess_mtp_coverage import assess
from qwen4_mtp.atoms.map_direct_block import validate as validate_direct


def run(metadata, config, checkpoint_names):
    assess(metadata, config)
    if not isinstance(checkpoint_names, (set, frozenset)):
        raise ValueError("pinned checkpoint names must be a set")
    cfg = dict(config, num_hidden_layers=1, layer_types=["full_attention"])
    layer = config["num_hidden_layers"]
    source_prefix = f"blk.{layer}."
    mapped, checkpoint_targets, targets = {}, set(), set()
    for raw in metadata["tensors"]:
        original = raw["name"]
        if original.startswith(source_prefix + "nextn."):
            continue
        record = dict(
            raw,
            name="blk.0." + original[len(source_prefix) :],
            type=GGMLQuantizationType(int(raw["type"])).name,
        )
        suffix = record["name"][6:]
        target = ckpt = None
        if suffix in (
            "hc_attn_down_inject.weight",
            "hc_ffn_down_inject.weight",
            "hc_attn_up.weight",
            "hc_ffn_up.weight",
        ):
            result = hc(record, cfg)
        elif suffix in ("hc_attn_norm.weight", "hc_ffn_norm.weight"):
            result = hc_norm(record, cfg)
        elif suffix in ("indexer.q_proj.weight", "indexer.k_proj.weight"):
            result = indexer(record, cfg)
        elif suffix in ("ffn_gate_exps.weight", "ffn_up_exps.weight"):
            result = expert(record, cfg)
        elif suffix == "ffn_down_exps.weight":
            result = expert_down(record, cfg)
        elif suffix == "ffn_gate_inp.weight":
            target = router(record, cfg)
            result = None
        else:
            if not validate_direct(record, cfg):
                raise ValueError(f"unknown MTP block record: {original}")
            target = backbone_name(record["name"], cfg["layer_types"])
            result = None
        if result:
            target, ckpt = result
        if target is None or target in targets:
            raise ValueError(f"unsupported or duplicate MTP block mapping: {original}")
        targets.add(target)
        paths = ckpt if isinstance(ckpt, tuple) else (ckpt or target,)
        for path in paths:
            prefix = "model.language_model.layers.0."
            if not path.startswith(prefix):
                raise ValueError("unexpected MTP checkpoint mapping prefix")
            checkpoint_targets.add("mtp.layers.0." + path[len(prefix) :])
        mapped[original] = target
    expected = {name for name in checkpoint_names if name.startswith("mtp.layers.0.")}
    if not expected or checkpoint_targets != expected or len(mapped) != 24:
        missing = sorted(expected - checkpoint_targets)
        extra = sorted(checkpoint_targets - expected)
        raise ValueError(f"MTP checkpoint mismatch: missing {missing}, extra {extra}")
    return mapped, cfg
