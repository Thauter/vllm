"""Combine decoded GPU batches into [tokens, heads, 128] on the input device."""

import torch


def combine(
    chunks: list[torch.Tensor], shape: tuple[int, int], device, dtype
) -> torch.Tensor:
    if not chunks:
        return torch.empty((*shape, 128), device=device, dtype=dtype)
    rows = chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=0)
    result = rows.to(device=device, dtype=dtype)
    if result.ndim != 2 or tuple(result.shape) != (shape[0] * shape[1], 128):
        raise ValueError("decoded GPU batches do not match the PLE ID shape")
    return result.reshape(*shape, 128)
