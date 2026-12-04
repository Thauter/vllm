"""Invert GGUF effective scales only when BF16 loading preserves them exactly."""
import torch


def invert(source, width):
    if (not isinstance(source, torch.Tensor) or source.dtype != torch.float32
        or source.device.type != "cpu" or tuple(source.shape) != (width,)
        or not torch.isfinite(source).all()):
        raise ValueError("invalid GGUF norm tensor")
    result = source - 1.0
    if not torch.equal(result.to(torch.bfloat16).float() + 1.0, source):
        raise ValueError("BF16 zero-centered norm would alter GGUF effective scale")
    return result
