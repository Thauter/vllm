"""Handoff: plugin quantized HC records to vLLM unquantized linear weights."""
import re
import torch
from qwen4_text.atoms.dequantize_hc import decode
from qwen4_text.atoms.pad_hc import pad

_PATTERN = re.compile(r"^model\.language_model\.layers\.(\d+)\._gguf_hc_(attn|ffn)_(down_inject|up)\.(weight_type|weight)$")


def run(weights, config):
    hidden, hc, rank, layers = (config.get(k) for k in
                                  ("hidden_size", "hc_count", "hc_lowrank", "num_hidden_layers"))
    seen = {}
    for name, tensor in weights:
        match = _PATTERN.fullmatch(name)
        if match is None:
            if "._gguf_hc_" in name:
                raise ValueError("unknown HC temporary tensor")
            yield name, tensor
            continue
        if any(type(x) is not int or x <= 0 for x in (hidden, hc, rank, layers)):
            raise ValueError("missing HC dimensions")
        layer, branch, part, kind = match.groups()
        if int(layer) >= layers:
            raise ValueError("HC layer outside trunk")
        key = (layer, branch, part)
        state = seen.setdefault(key, {})
        if kind in state:
            raise ValueError("duplicate HC weight or type")
        if kind == "weight_type":
            if (not isinstance(tensor, torch.Tensor) or tensor.numel() != 1
                or tensor.dtype not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)):
                raise ValueError("invalid HC quantization type scalar")
            state[kind] = int(tensor.item())
            if state[kind] not in (int(8), int(13)):
                raise ValueError("unsupported HC quantization type")
            continue
        if "weight_type" not in state:
            raise ValueError("HC type must precede data")
        state[kind] = True
        width, rows = ((hidden * hc, rank + hc) if part == "down_inject" else (rank, hidden * hc))
        dense = decode(tensor, state["weight_type"], rows, width)
        if part == "down_inject":
            dense = pad(dense, rows, width)
            suffix = "input_mix_weight_down_block_inject.weight"
        else:
            suffix = "input_mix_weight_up.weight"
        layer_branch = "attn" if branch == "attn" else "mlp"
        target = f"model.language_model.layers.{layer}.{layer_branch}_hyper_connection.{suffix}"
        yield target, dense
    for layer, branch, _ in seen:
        if any((layer, branch, part) not in seen for part in ("down_inject", "up")):
            raise ValueError(f"incomplete HC projection pair: {(layer, branch)}")
    for key, state in seen.items():
        if set(state) != {"weight_type", "weight"}:
            raise ValueError(f"incomplete HC stream: {key}")
