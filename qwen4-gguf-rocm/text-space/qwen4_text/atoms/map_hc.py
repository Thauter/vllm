"""Recognize trunk hyperconnection projection records with exact metadata."""
import re


def map_hc(record, config):
    match = re.fullmatch(r"blk\.(\d+)\.hc_(attn|ffn)_(down_inject|up)\.weight", record.get("name") or "")
    if not match:
        return None
    layer, branch, part = match.groups()
    layer = int(layer)
    hidden, hc, rank, layers = (config.get(k) for k in
                                  ("hidden_size", "hc_count", "hc_lowrank", "num_hidden_layers"))
    if any(type(x) is not int or x <= 0 for x in (hidden, hc, rank, layers)) or layer >= layers:
        return None
    width, rows = ((hidden * hc, rank + hc) if part == "down_inject" else (rank, hidden * hc))
    if record.get("shape") != [width, rows] or record.get("type") not in ("Q8_0", "Q5_K"):
        return None
    block = 32 if record["type"] == "Q8_0" else 256
    if width % block:
        return None
    branch_name = "attn" if branch == "attn" else "mlp"
    prefix = f"model.language_model.layers.{layer}.{branch_name}_hyper_connection."
    temporary = f"model.language_model.layers.{layer}._gguf_hc_{branch}_{part}.weight"
    if part == "down_inject":
        checkpoints = (prefix + "input_mix_weight_down.weight", prefix + "block_inject_weight.weight")
    else:
        checkpoints = (prefix + "input_mix_weight_up.weight",)
    return temporary, checkpoints
