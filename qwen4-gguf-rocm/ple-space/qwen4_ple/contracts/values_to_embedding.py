"""Handoff: decoded GGUF rows -> vLLM PLE embedding-shaped tensor."""
from qwen4_ple.atoms.values_to_tensor import make_tensor


def convert(rows, shape, ids, dtype):
    return make_tensor(rows, shape, ids.device, dtype)
