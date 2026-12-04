"""Validate exactly one temporary GGUF Q5_K tensor and its type sidecar."""

import torch


def read_stream(weights):
    expected = {"mtp._gguf_eh_proj.weight_type", "mtp._gguf_eh_proj.weight"}
    values = {}
    for name, value in weights:
        if name not in expected or name in values:
            raise ValueError("unexpected or duplicate MTP projection stream entry")
        if not isinstance(value, torch.Tensor):
            raise ValueError("MTP projection stream must contain tensors")
        values[name] = value
    if set(values) != expected:
        raise ValueError("MTP projection stream is incomplete")
    weight_type = values["mtp._gguf_eh_proj.weight_type"]
    if weight_type.numel() != 1 or weight_type.dtype not in (
        torch.uint8,
        torch.int16,
        torch.int32,
        torch.int64,
    ):
        raise ValueError("MTP projection has invalid weight type sidecar")
    if int(weight_type.item()) != 13:
        raise ValueError("MTP projection must use Q5_K")
    return weight_type, values["mtp._gguf_eh_proj.weight"]
