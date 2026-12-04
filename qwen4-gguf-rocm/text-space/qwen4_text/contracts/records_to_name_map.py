"""Validate every candidate and refuse a name map if any tensor is unknown."""
from qwen4_text.contracts.record_to_hc import run as map_hc
from qwen4_text.contracts.record_to_hc_norm import run as map_hc_norm
from qwen4_text.contracts.record_to_final_hc import run as map_final_hc
from qwen4_text.contracts.record_to_ple import run as map_ple
from qwen4_text.atoms.check_checkpoint_names import check_checkpoint_names
from qwen4_text.contracts.record_to_router_gate import run as map_router
from qwen4_text.contracts.record_to_linear_norm import run as map_norm
from qwen4_text.contracts.record_to_indexer_part import run as map_indexer
from qwen4_text.contracts.record_to_expert_part import run as map_expert
from qwen4_text.contracts.record_to_down_expert import run as map_down

def run(records, config, checkpoint_names):
    fields = ("hidden_size", "num_experts", "num_hidden_layers", "linear_value_head_dim",
              "indexer_n_heads", "indexer_kv_heads", "indexer_head_dim", "moe_intermediate_size")
    if any(type(config.get(x)) is not int or config[x] <= 0 for x in fields):
        raise ValueError("invalid Qwen4 model dimensions")
    layers = config.get("layer_types")
    if not isinstance(layers, list) or len(layers) != config["num_hidden_layers"]:
        raise ValueError("model layer types do not match the trunk layer count")
    if any(kind not in ("linear_attention", "full_attention") for kind in layers):
        raise ValueError("unsupported Qwen4 trunk layer type")
    if not records:
        raise ValueError("empty GGUF tensor inventory")
    result, unsupported, seen, targets, checkpoint_targets = {}, [], set(), set(), set()
    for record in records:
        name = record["name"]
        if name in seen:
            raise ValueError(f"duplicate GGUF tensor: {name}")
        seen.add(name)
        checkpoint_target = None
        if name.endswith(".ffn_gate_inp.weight"):
            target = map_router(record, config)
        elif name.endswith(".ssm_norm.weight"):
            target = map_norm(record, config)
        elif name.endswith((".indexer.q_proj.weight", ".indexer.k_proj.weight")):
            mapped = map_indexer(record, config)
            target, checkpoint_target = mapped if mapped else (None, None)
        elif name.endswith((".ffn_gate_exps.weight", ".ffn_up_exps.weight")):
            mapped = map_expert(record, config)
            target, checkpoint_target = mapped if mapped else (None, None)
        elif name.endswith(".ffn_down_exps.weight"):
            mapped = map_down(record, config)
            target, checkpoint_target = mapped if mapped else (None, None)
        elif name.endswith((".hc_attn_norm.weight", ".hc_ffn_norm.weight")) or name == "output_hc_norm.weight":
            mapped = map_hc_norm(record, config)
            target, checkpoint_target = mapped if mapped else (None, None)
        elif name in ("output_hc_down.weight", "output_hc_up.weight"):
            mapped = map_final_hc(record, config)
            target, checkpoint_target = mapped if mapped else (None, None)
        elif ".ple_" in name and name.endswith(".weight"):
            mapped = map_ple(record, config)
            target, checkpoint_target = mapped if mapped else (None, None)
        elif name.endswith((".hc_attn_down_inject.weight", ".hc_ffn_down_inject.weight",
                            ".hc_attn_up.weight", ".hc_ffn_up.weight")):
            mapped = map_hc(record, config)
            target, checkpoint_target = mapped if mapped else (None, None)
        else:
            target = None
        if target is None:
            unsupported.append(name)
        else:
            if target in targets:
                raise ValueError(f"duplicate destination tensor: {target}")
            targets.add(target)
            if isinstance(checkpoint_target, tuple):
                checkpoint_targets.update(checkpoint_target)
            else:
                checkpoint_targets.add(checkpoint_target or target)
            result[name] = target
    check_checkpoint_names(checkpoint_targets, checkpoint_names)
    if unsupported:
        raise ValueError(f"Qwen4 adapter unresolved {len(unsupported)}/{len(records)} tensors; "
                         f"examples: {sorted(unsupported)[:8]}")
    required = {f"blk.{i}.ffn_gate_inp.weight" for i in range(len(layers))}
    required |= {f"blk.{i}.ssm_norm.weight" for i, layer in enumerate(layers)
                 if layer == "linear_attention"}
    required |= {f"blk.{i}.indexer.{part}_proj.weight" for i, layer in enumerate(layers)
                 if layer == "full_attention" for part in ("q", "k")}
    by_name = {record["name"]: record for record in records}
    for i in range(len(layers)):
        gate, up, down = (f"blk.{i}.ffn_gate_exps.weight", f"blk.{i}.ffn_up_exps.weight",
                          f"blk.{i}.ffn_down_exps.weight")
        if gate in result or up in result or down in result:
            required.update((gate, up, down))
            if gate in result and up in result and by_name[gate]["type"] != by_name[up]["type"]:
                raise ValueError("gate and up expert quantization types must match")
    missing = required - result.keys()
    if missing:
        raise ValueError(f"Qwen4 subset fixture missing {len(missing)} required tensors")
    return result
