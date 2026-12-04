"""Handoff: verified GGUF PLE hash metadata to vLLM's real buffer loader."""
import torch

def load(model, metadata):
    if model.ngram_heads_vocab_sizes.cpu().tolist() != metadata["sizes"]:
        raise ValueError("vLLM PLE head sizes disagree with GGUF")
    if model.ngram_heads_offsets.cpu().tolist() != metadata["offsets"]:
        raise ValueError("vLLM PLE head offsets disagree with GGUF")
    values = [
        ("layer_multipliers", torch.tensor(metadata["multipliers"], dtype=torch.int64)),
        ("ngram_heads_offsets", torch.tensor(metadata["offsets"], dtype=torch.int64)),
        ("ngram_heads_vocab_sizes", torch.tensor(metadata["sizes"], dtype=torch.int64)),
    ]
    expected = {name for name, _ in values}
    if model.load_weights(values) != expected:
        raise RuntimeError("vLLM PLE hash buffer loader did not accept all inputs")
