"""Handoff: flattened PLE ID list -> bounded batches; preserve original shape."""
from qwen4_ple.atoms.ids_to_list import ids_to_list
from qwen4_ple.atoms.make_id_batches import make_batches


def prepare(ids, batch_size):
    indices, shape = ids_to_list(ids)
    return make_batches(indices, batch_size), shape
