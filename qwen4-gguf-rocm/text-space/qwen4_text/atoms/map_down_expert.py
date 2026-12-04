"""Recognize K-quant trunk expert down projections and the HF checkpoint name."""
import re

def map_down_expert(record, config):
    match = re.fullmatch(r"blk\.(\d+)\.ffn_down_exps\.weight", record.get("name") or "")
    if not match:
        return None
    layer = int(match.group(1))
    if (layer >= config["num_hidden_layers"] or config["moe_intermediate_size"] % 256
            or record.get("shape") != [config["moe_intermediate_size"], config["hidden_size"], config["num_experts"]]
            or record.get("type") not in ("Q4_K", "Q5_K", "Q6_K")):
        return None
    prefix = f"model.language_model.layers.{layer}.mlp.experts."
    return prefix + "0.down_proj.weight", prefix + "down_proj"
