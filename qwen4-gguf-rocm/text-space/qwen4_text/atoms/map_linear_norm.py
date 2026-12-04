"""Match only untouched Qwen4 linear-attention normalization weights."""
import re

def map_linear_norm(record, value_head_dim, layer_types):
    name = record.get("name")
    match = re.fullmatch(r"blk\.(\d+)\.ssm_norm\.weight", name or "")
    if not match:
        return None
    layer = int(match.group(1))
    if (layer >= len(layer_types) or layer_types[layer] != "linear_attention"
            or record.get("shape") != [value_head_dim] or record.get("type") != "F32"):
        return None
    return f"model.language_model.layers.{layer}.linear_attn.norm.weight"
