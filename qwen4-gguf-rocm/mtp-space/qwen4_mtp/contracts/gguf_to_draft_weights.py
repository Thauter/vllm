"""Assemble validated decoder, head and shared-vocabulary draft entries."""

from gguf import GGUFReader

from qwen4_mtp.contracts.gguf_to_hc_head import run as hc_head
from qwen4_mtp.contracts.gguf_to_mtp_block import run as block
from qwen4_mtp.contracts.gguf_to_mtp_norms import run as norms
from qwen4_mtp.contracts.gguf_to_mtp_subset import run as projections


def run(path, text, checkpoint_names, *, dtype, device):
    from vllm_gguf_plugin.weight_utils import gguf_quant_weights_iterator

    h, vocab = text["hidden_size"], text["vocab_size"]
    expected = {
        "token_embd.weight": ("embed_tokens.weight", "IQ4_NL"),
        "output.weight": ("lm_head.weight", "Q6_K"),
    }
    reader = GGUFReader(path)
    for name, (_, typ) in expected.items():
        found = [x for x in reader.tensors if x.name == name]
        if (
            len(found) != 1
            or list(found[0].shape) != [h, vocab]
            or found[0].tensor_type.name != typ
        ):
            raise ValueError(f"unsupported shared vocabulary tensor: {name}")
    del reader
    weights = block(path, text, checkpoint_names)
    weights += projections(path, text)
    weights += norms(path, text)
    weights += hc_head(path, text, dtype=dtype, device=device)
    vocab_weights = list(
        gguf_quant_weights_iterator(path, {k: v[0] for k, v in expected.items()})
    )
    names = {name for name, _ in vocab_weights}
    if names != {
        "embed_tokens.weight",
        "embed_tokens.weight_type",
        "lm_head.weight",
        "lm_head.weight_type",
    }:
        raise ValueError("incomplete shared-vocabulary stream")
    weights += vocab_weights
    names = [name for name, _ in weights]
    if len(names) != len(set(names)):
        raise ValueError("duplicate draft weights")
    return weights
