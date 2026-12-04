"""Qwen4 GGUF PLE row lookup for a single vLLM worker.

Input ngram_ids are global row IDs already hashed by vLLM. Supports TP=1 only.
CPU mode is always available; GPU mode requires the optional GGUF plugin and a
CUDA/ROCm input. Auto chooses GPU if available, otherwise CPU. Every backend
uses bounded batches. The optional resident table keeps the original packed
rows on the GPU for the lifetime of the model.
"""

import torch

from qwen4_ple.contracts.backend_selection import choose
from qwen4_ple.contracts.cpu_values_to_embedding import lookup as cpu_lookup
from qwen4_ple.contracts.gpu_values_to_embedding import lookup as gpu_lookup
from qwen4_ple.contracts.metadata_to_packed_table import load as load_packed_table
from qwen4_ple.contracts.packed_table_to_embedding import lookup as resident_lookup


class Qwen4PLEGather(torch.nn.Module):
    def __init__(
        self,
        path: str,
        *,
        dtype: torch.dtype,
        tensor_parallel_size: int = 1,
        backend: str = "cpu",
        batch_size: int = 256,
        resident_device: torch.device | None = None,
    ):
        super().__init__()
        if tensor_parallel_size != 1:
            raise ValueError(
                "this experimental adapter requires tensor parallel size 1"
            )
        if (
            backend not in ("cpu", "gpu", "auto")
            or type(batch_size) is not int
            or not 1 <= batch_size <= 8192
        ):
            raise ValueError("invalid backend or batch size")
        self.path = path
        self.params_dtype = dtype
        self.embedding_dim = 128
        self.backend = backend
        self.batch_size = batch_size
        table: torch.Tensor | None = None
        if resident_device is not None:
            if backend != "gpu":
                raise ValueError("resident PLE requires the GPU backend")
            table = load_packed_table(path, resident_device)
        self.register_buffer("_packed_table", table, persistent=False)

    def forward(self, ngram_ids: torch.Tensor) -> torch.Tensor:
        if self._packed_table is not None:
            return resident_lookup(
                self._packed_table, ngram_ids, self.params_dtype, self.batch_size
            )
        backend = choose(self.backend, ngram_ids.device)
        lookup = gpu_lookup if backend == "gpu" else cpu_lookup
        return lookup(self.path, ngram_ids, self.params_dtype, self.batch_size)
