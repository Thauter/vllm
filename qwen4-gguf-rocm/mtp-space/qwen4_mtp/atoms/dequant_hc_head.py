"""Dequantize one packed Q5_K projection using vLLM GGUF GPU kernels."""

import torch


def dequantize(value, rows, columns, dtype, device):
    from vllm_gguf_plugin import ops

    if torch.device(device).type != "cuda" or dtype not in (
        torch.bfloat16,
        torch.float16,
        torch.float32,
    ):
        raise ValueError("HC head dequantization requires ROCm/CUDA and floating dtype")
    return ops.ggml_dequantize(value.to(device), 13, rows, columns, dtype)
