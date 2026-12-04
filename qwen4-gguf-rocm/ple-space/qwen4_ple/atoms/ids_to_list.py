"""Convert vLLM PLE n-gram row IDs into bounded CPU IDs and original shape."""
import torch


def ids_to_list(ids: torch.Tensor) -> tuple[list[int], tuple[int, int]]:
    if ids.ndim != 2 or ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("expected a rank-two integer tensor of PLE row IDs")
    if ids.numel() > 1000000:
        raise ValueError("at most 1000000 PLE IDs are supported per call")
    return ids.detach().to(device="cpu", dtype=torch.int64).reshape(-1).tolist(), tuple(ids.shape)
