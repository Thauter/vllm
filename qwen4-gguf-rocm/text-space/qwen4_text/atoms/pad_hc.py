"""Pad HC down/inject rows to the vLLM merged layer's 16-row alignment."""
import torch


def pad(dense, rows, width):
    if (not isinstance(dense, torch.Tensor) or dense.dtype != torch.float32
        or dense.device.type != "cpu" or tuple(dense.shape) != (rows, width)):
        raise ValueError("invalid decoded HC matrix")
    padding = (-rows) % 16
    if not padding:
        return dense
    return torch.cat((dense, torch.zeros((padding, width), dtype=dense.dtype)), dim=0)
