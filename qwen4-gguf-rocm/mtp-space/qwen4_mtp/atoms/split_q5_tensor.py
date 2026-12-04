"""Split packed Q5_K projection rows into contiguous, block-aligned halves."""

import torch


def split_q5_tensor(weight, rows, half_bytes):
    if not isinstance(weight, torch.Tensor) or weight.dtype != torch.uint8:
        raise ValueError("expected a packed Q5_K uint8 tensor")
    if (
        type(rows) is not int
        or type(half_bytes) is not int
        or rows <= 0
        or half_bytes <= 0
    ):
        raise ValueError("invalid packed projection dimensions")
    if tuple(weight.shape) != (rows, 2 * half_bytes):
        raise ValueError("packed projection tensor shape mismatch")
    return weight[:, :half_bytes].contiguous(), weight[:, half_bytes:].contiguous()
