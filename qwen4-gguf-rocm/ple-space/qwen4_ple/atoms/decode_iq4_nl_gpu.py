"""Decode a bounded batch of IQ4_NL rows using the optional GGUF GPU plugin."""
import torch
from gguf import GGMLQuantizationType


def decode_gpu(rows: list[bytes], device: torch.device) -> torch.Tensor:
    if not rows or any(len(row) != 72 for row in rows):
        raise ValueError("expected a nonempty batch of 72-byte IQ4_NL rows")
    if device.type != "cuda":
        raise ValueError("GPU decoder requires a CUDA/ROCm device")
    from vllm_gguf_plugin import ops
    packed = torch.tensor(list(b"".join(rows)), dtype=torch.uint8, device=device)
    packed = packed.reshape(len(rows), 72)
    return ops.ggml_dequantize(packed, int(GGMLQuantizationType.IQ4_NL), len(rows), 128, torch.float32)
