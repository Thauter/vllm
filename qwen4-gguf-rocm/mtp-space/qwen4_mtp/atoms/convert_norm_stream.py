"""Validate and invert GGUF Qwen4 MTP zero-centred norm storage."""

import torch


def convert(entries, hidden_size, hc_count):
    expected = {
        "mtp.pre_fc_norm_embedding.weight": hidden_size,
        "mtp.pre_fc_norm_hidden.weight": hidden_size * hc_count,
    }
    if (
        type(hidden_size) is not int
        or hidden_size <= 0
        or type(hc_count) is not int
        or hc_count <= 1
    ):
        raise ValueError("invalid MTP norm dimensions")
    seen = {}
    for name, value in entries:
        if name not in expected or name in seen:
            raise ValueError(f"unexpected or duplicate MTP norm: {name}")
        if (
            not isinstance(value, torch.Tensor)
            or value.dtype != torch.float32
            or tuple(value.shape) != (expected[name],)
            or not torch.isfinite(value).all().item()
        ):
            raise ValueError(f"invalid MTP norm weight: {name}")
        seen[name] = value
    if set(seen) != set(expected):
        raise ValueError("incomplete MTP norm stream")
    return [(name, seen[name] - 1.0) for name in expected]
