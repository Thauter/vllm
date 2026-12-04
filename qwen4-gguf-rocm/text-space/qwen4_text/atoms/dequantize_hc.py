"""Dequantize one validated CPU HC packed matrix to FP32."""
import gguf
import numpy as np
import torch
from gguf.quants import dequantize


def decode(packed, quant_id, rows, width):
    allowed = {int(gguf.GGMLQuantizationType.Q8_0): gguf.GGMLQuantizationType.Q8_0,
               int(gguf.GGMLQuantizationType.Q5_K): gguf.GGMLQuantizationType.Q5_K}
    kind = allowed.get(quant_id)
    if kind is None or any(type(x) is not int or x <= 0 for x in (rows, width)):
        raise ValueError("unsupported HC quantization type or shape")
    block, size = gguf.GGML_QUANT_SIZES[kind]
    if width % block:
        raise ValueError("HC width must be block aligned")
    if (not isinstance(packed, torch.Tensor) or packed.dtype != torch.uint8
        or packed.device.type != "cpu" or tuple(packed.shape) != (rows, width // block * size)):
        raise ValueError("invalid HC packed matrix")
    dense = np.asarray(dequantize(packed.contiguous().numpy(), kind), dtype=np.float32)
    if dense.shape != (rows, width):
        raise ValueError("unexpected HC decoded shape")
    return torch.from_numpy(dense.copy())
