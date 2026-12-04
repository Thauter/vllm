"""Validate one Q5_K packed GPU tensor and its declared logical dimensions."""
import torch


def validate_request(packed, quant_type, rows, width):
    if quant_type != "Q5_K":
        raise ValueError("only Q5_K is supported")
    if type(rows) is not int or type(width) is not int or rows <= 0 or width <= 0:
        raise ValueError("rows and width must be positive integers")
    if width % 256:
        raise ValueError("Q5_K row width must be a multiple of 256")
    if (not isinstance(packed, torch.Tensor) or packed.device.type != "cuda"
        or packed.dtype != torch.uint8 or packed.ndim != 2
        or not packed.is_contiguous()
        or tuple(packed.shape) != (rows, width // 256 * 176)):
        raise ValueError("expected contiguous GPU uint8 rows of complete Q5_K blocks")
    return packed, rows, width
