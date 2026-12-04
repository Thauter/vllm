"""Validate the three PLE hash buffer entries before the real vLLM loader."""
import torch

def validate_weights(weights):
    expected = {"layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes"}
    entries = list(weights)
    names = [name for name, _ in entries]
    if len(names) != 3 or set(names) != expected:
        raise ValueError("only the three unique PLE hash buffers are supported")
    if any(not isinstance(value, torch.Tensor) or value.dtype != torch.int64 for _, value in entries):
        raise ValueError("PLE hash buffer entries must be int64 tensors")
    return entries
