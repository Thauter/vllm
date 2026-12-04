"""Invoke the selected Q5_K backend and validate its FP32 GPU output."""
import torch


def invoke_backend(function, packed, rows, width):
    result = function(packed, rows, width, torch.float32)
    if (not isinstance(result, torch.Tensor) or result.dtype != torch.float32
        or result.device != packed.device or tuple(result.shape) != (rows, width)):
        raise RuntimeError("plugin returned an invalid Q5_K decode result")
    return result
