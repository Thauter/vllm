"""Validate exact MTP head GGUF stream before any tensor conversion."""

import torch


def validate(entries, hidden_size, hc_count, rank):
    if any(type(x) is not int or x <= 0 for x in (hidden_size, hc_count, rank)):
        raise ValueError("invalid HC head dimensions")
    width = hidden_size * hc_count
    if hc_count <= 1 or width % 256 or rank % 256:
        raise ValueError("unsupported Q5_K HC head alignment")
    expected = {
        "mtp.hyper_connection_mixer.input_mix_weight_type_down.weight_type": (),
        "mtp.hyper_connection_mixer.input_mix_weight_down.weight": (
            rank,
            width // 256 * 176,
        ),
        "mtp.hyper_connection_mixer.input_mix_weight_type_up.weight_type": (),
        "mtp.hyper_connection_mixer.input_mix_weight_up.weight": (
            width,
            rank // 256 * 176,
        ),
        "mtp.hyper_connection_mixer.hc_norm.weight": (width,),
    }
    seen = {}
    for name, value in entries:
        if name not in expected or name in seen or not isinstance(value, torch.Tensor):
            raise ValueError(f"unexpected HC head weight: {name}")
        if tuple(value.shape) != expected[name]:
            raise ValueError(f"invalid HC head shape: {name}")
        if name.endswith("weight_type"):
            if value.dtype not in (torch.int32, torch.int64) or value.item() != 13:
                raise ValueError("HC head requires Q5_K")
        elif name.endswith("hc_norm.weight"):
            if value.dtype != torch.float32 or not torch.isfinite(value).all().item():
                raise ValueError("HC head norm requires finite F32")
        elif value.dtype != torch.uint8:
            raise ValueError("HC head projection requires packed bytes")
        seen[name] = value
    if set(seen) != set(expected):
        raise ValueError("incomplete HC head weights")
    return seen
