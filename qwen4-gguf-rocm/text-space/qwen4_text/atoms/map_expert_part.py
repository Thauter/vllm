"""Recognize K-quant trunk expert gate/up tensors and their HF checkpoint."""
import re

def map_expert_part(record, config):
    match = re.fullmatch(r"blk\.(\d+)\.ffn_(gate|up)_exps\.weight", record.get("name") or "")
    if not match:
        return None
    layer, part = int(match.group(1)), match.group(2)
    if (layer >= config["num_hidden_layers"] or config["hidden_size"] % 256
            or record.get("shape") != [config["hidden_size"], config["moe_intermediate_size"], config["num_experts"]]
            or record.get("type") not in ("Q4_K", "Q5_K")):
        return None
    prefix = f"model.language_model.layers.{layer}.mlp.experts."
    return prefix + f"0.{part}_proj.weight", prefix + "gate_up_proj"
