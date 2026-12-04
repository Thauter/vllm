"""Select Qwen4 GGUF gated delta network tensors to restore."""

import re

_TARGETS = {
    "attn_qkv_gate.weight": "_gguf_qkvz.weight",
    "ssm_beta_alpha.weight": "_gguf_ba.weight",
    "ssm_out.weight": "_gguf_out.weight",
    "ssm_a": "_gguf_a",
    "ssm_dt.bias": "_gguf_dt.bias",
    "ssm_conv1d.weight": "_gguf_conv.weight",
}


def map_weight(name: str, layers: list[str]) -> str | None:
    match = re.fullmatch(r"blk\.(\d+)\.(.+)", name)
    if not match:
        return None
    index, suffix = int(match[1]), match[2]
    if index >= len(layers) or layers[index] != "linear_attention":
        return None
    target = _TARGETS.get(suffix)
    if target is not None:
        return f"model.language_model.layers.{index}.linear_attn.{target}"
    return None
