"""Upload one validated IQ4_NL tensor in bounded host chunks."""

import os

import torch

_BYTES_PER_ROW = 72
_CHUNK_ROWS = 262_144


def _fingerprint(stat):
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def upload(
    path: str,
    offset: int,
    rows: int,
    expected_fingerprint: tuple,
    device: torch.device,
) -> torch.Tensor:
    if device.type != "cuda" or offset < 0 or rows <= 0:
        raise ValueError("expected a nonempty packed PLE table on CUDA/ROCm")
    with open(path, "rb", buffering=0) as source:
        before = _fingerprint(os.fstat(source.fileno()))
        if before != expected_fingerprint:
            raise RuntimeError("PLE shard changed after metadata validation")
        if before[2] < offset + rows * _BYTES_PER_ROW:
            raise ValueError("tensor data is truncated")

        table = torch.empty((rows, _BYTES_PER_ROW), dtype=torch.uint8, device=device)
        staging = bytearray(min(rows, _CHUNK_ROWS) * _BYTES_PER_ROW)
        view = memoryview(staging)
        with torch.device("cpu"):
            raw = torch.frombuffer(staging, dtype=torch.uint8)
        source.seek(offset)
        for chunk in table.split(_CHUNK_ROWS):
            size = chunk.numel()
            filled = 0
            while filled < size:
                count = source.readinto(view[filled:size])
                if not count:
                    raise OSError("short read while loading PLE table")
                filled += count
            chunk.view(-1).copy_(raw[:size], non_blocking=False)
        if (
            _fingerprint(os.fstat(source.fileno())) != before
            or _fingerprint(os.stat(path)) != before
        ):
            raise RuntimeError("PLE shard changed while loading the table")
    return table
