"""Handoff: CPU decoded values -> vLLM embedding-shaped output tensor."""
from qwen4_ple.contracts.cpu_batches_to_values import decode
from qwen4_ple.contracts.values_to_embedding import convert


def lookup(path, ids, dtype, batch_size):
    values, shape = decode(path, ids, batch_size)
    return convert(values, shape, ids, dtype)
