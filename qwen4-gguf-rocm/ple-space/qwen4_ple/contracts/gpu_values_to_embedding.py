"""Handoff: decoded GPU batches -> vLLM embedding-shaped output tensor."""
from qwen4_ple.atoms.combine_gpu_values import combine
from qwen4_ple.contracts.gpu_batches_to_values import decode_batches


def lookup(path, ids, dtype, batch_size):
    values, shape = decode_batches(path, ids, batch_size)
    return combine(values, shape, ids.device, dtype)
