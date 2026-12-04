"""Gather bounded batches of packed PLE rows on their resident GPU."""

from collections.abc import Iterator

import torch


def gather(
    table: torch.Tensor, ids: torch.Tensor, batch_size: int
) -> Iterator[torch.Tensor]:
    if ids.device != table.device:
        raise ValueError("PLE IDs and the packed table must use the same device")
    if ids.ndim != 2 or ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("expected a rank-two integer tensor of PLE row IDs")
    if ids.numel() > 1_000_000:
        raise ValueError("at most 1000000 PLE IDs are supported per call")
    for indices in ids.reshape(-1).split(batch_size):
        if indices.numel():
            yield table.index_select(0, indices)
