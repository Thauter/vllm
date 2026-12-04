"""Decode a bounded batch of IQ4_NL rows using the optional GGUF GPU plugin."""

import torch
from gguf import GGMLQuantizationType


def decode_packed(packed: torch.Tensor) -> torch.Tensor:
    if (
        packed.device.type != "cuda"
        or packed.dtype != torch.uint8
        or packed.ndim != 2
        or packed.shape[1] != 72
        or packed.shape[0] == 0
    ):
        raise ValueError("expected packed GPU IQ4_NL rows")
    from vllm_gguf_plugin import ops

    return ops.ggml_dequantize(
        packed, int(GGMLQuantizationType.IQ4_NL), packed.shape[0], 128, torch.float32
    )


def decode_gpu(rows: list[bytes], device: torch.device) -> torch.Tensor:
    if not rows or any(len(row) != 72 for row in rows):
        raise ValueError("expected a nonempty batch of 72-byte IQ4_NL rows")
    if device.type != "cuda":
        raise ValueError("GPU decoder requires a CUDA/ROCm device")
    packed = torch.tensor(list(b"".join(rows)), dtype=torch.uint8, device=device)
    return decode_packed(packed.reshape(len(rows), 72))
