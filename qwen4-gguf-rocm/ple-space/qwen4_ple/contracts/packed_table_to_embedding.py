"""Decode GPU-resident packed PLE rows into vLLM embedding layout."""

from qwen4_ple.atoms.combine_gpu_values import combine
from qwen4_ple.atoms.decode_iq4_nl_gpu import decode_packed
from qwen4_ple.atoms.gather_packed_rows import gather


def lookup(table, ids, dtype, batch_size):
    values = [decode_packed(rows) for rows in gather(table, ids, batch_size)]
    return combine(values, tuple(ids.shape), ids.device, dtype)
