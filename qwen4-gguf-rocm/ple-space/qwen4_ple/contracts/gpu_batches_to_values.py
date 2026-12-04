"""Handoff: bounded ID batches -> GPU decoded GGUF row tensors."""
from qwen4_ple.contracts.ids_to_batches import prepare
from qwen4_ple.contracts.rows_to_gpu_values import decode


def decode_batches(path, ids, batch_size):
    batches, shape = prepare(ids, batch_size)
    return [decode(path, batch, ids.device) for batch in batches], shape
