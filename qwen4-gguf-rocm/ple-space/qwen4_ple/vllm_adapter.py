"""Standalone Qwen4 PLE lookup adapter; not installed into vLLM or Studio.

Input ngram_ids are global row IDs already hashed by vLLM. Supports TP=1 only.
CPU mode is always available; GPU mode requires the optional GGUF plugin and a
CUDA/ROCm input. Auto chooses GPU if available, otherwise CPU. Every backend
uses bounded batches. Synchronous I/O and host ID transfer are not graph-safe.
"""
import torch

from qwen4_ple.contracts.backend_selection import choose
from qwen4_ple.contracts.cpu_values_to_embedding import lookup as cpu_lookup
from qwen4_ple.contracts.gpu_values_to_embedding import lookup as gpu_lookup


class Qwen4PLEGather(torch.nn.Module):
    def __init__(self, path: str, *, dtype: torch.dtype, tensor_parallel_size: int = 1,
                 backend: str = "cpu", batch_size: int = 256):
        super().__init__()
        if tensor_parallel_size != 1:
            raise ValueError("this experimental adapter requires tensor parallel size 1")
        if backend not in ("cpu", "gpu", "auto") or type(batch_size) is not int or not 1 <= batch_size <= 8192:
            raise ValueError("invalid backend or batch size")
        self.path = path
        self.params_dtype = dtype
        self.embedding_dim = 128
        self.backend = backend
        self.batch_size = batch_size

    def forward(self, ngram_ids: torch.Tensor) -> torch.Tensor:
        backend = choose(self.backend, ngram_ids.device)
        lookup = gpu_lookup if backend == "gpu" else cpu_lookup
        return lookup(self.path, ngram_ids, self.params_dtype, self.batch_size)
