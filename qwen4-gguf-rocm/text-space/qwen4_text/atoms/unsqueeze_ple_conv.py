"""Restore the singleton group axis removed from PLE depthwise convolution."""
import torch


def unsqueeze(source, rows, kernel):
    if (not isinstance(source, torch.Tensor) or source.dtype != torch.float16
        or source.device.type != "cpu" or tuple(source.shape) != (rows, kernel)):
        raise ValueError("invalid PLE convolution tensor")
    return source.unsqueeze(1)
