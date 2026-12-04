"""Convert decoded float rows into the embedding tensor expected by vLLM.

Input: decoded 128-value rows, original [tokens, heads] shape, device and dtype.
Output: tensor [tokens, heads, 128] with requested device and dtype.
"""
import torch


def make_tensor(rows: list[list[float]], shape: tuple[int, int], device, dtype) -> torch.Tensor:
    if len(rows) != shape[0] * shape[1] or any(len(row) != 128 for row in rows):
        raise ValueError("decoded rows do not match the PLE ID shape")
    return torch.tensor(rows, dtype=dtype, device=device).reshape(*shape, 128)
