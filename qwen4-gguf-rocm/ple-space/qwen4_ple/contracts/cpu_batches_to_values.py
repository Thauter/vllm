"""Handoff: bounded ID batches -> CPU decoded GGUF row values."""
from qwen4_ple.contracts.ids_to_batches import prepare
from qwen4_ple.contracts.rows_to_values import gather


def decode(path, ids, batch_size):
    batches, shape = prepare(ids, batch_size)
    values = []
    for batch in batches:
        values.extend(gather(path, batch))
    return values, shape
