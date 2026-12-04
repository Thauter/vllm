"""Handoff: unique encoded row batch to GPU decoder, restoring input order."""
import torch
from qwen4_ple.atoms.decode_iq4_nl_gpu import decode_gpu
from qwen4_ple.atoms.unique_ids import unique_ids
from qwen4_ple.contracts.metadata_to_rows import read


def decode(path, indices, device):
    unique, inverse = unique_ids(indices)
    decoded = decode_gpu(read(path, unique), device)
    if len(unique) == len(indices):
        return decoded
    positions = torch.tensor(inverse, dtype=torch.long, device=device)
    return decoded.index_select(0, positions)
