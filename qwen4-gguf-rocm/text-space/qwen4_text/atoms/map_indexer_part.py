"""Recognize one BF16 Qwen4 indexer part and its fused checkpoint target."""
import re

def map_indexer_part(record, config):
    match = re.fullmatch(r"blk\.(\d+)\.indexer\.(q|k)_proj\.weight", record.get("name") or "")
    if not match:
        return None
    layer, part = int(match.group(1)), match.group(2)
    if layer >= len(config["layer_types"]) or config["layer_types"][layer] != "full_attention":
        return None
    heads = config["indexer_n_heads"] if part == "q" else config["indexer_kv_heads"]
    shape = [config["hidden_size"], heads * config["indexer_head_dim"]]
    if record.get("shape") != shape or record.get("type") != "BF16":
        return None
    prefix = f"model.language_model.layers.{layer}.self_attn.indexer."
    return prefix + f"_gguf_{part}_part.weight", prefix + "index_qk_proj.weight"
