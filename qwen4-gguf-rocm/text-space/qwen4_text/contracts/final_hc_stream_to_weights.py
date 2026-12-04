"""Handoff: quantized final HC projections to unquantized vLLM parameters."""
import re
import torch
from qwen4_text.atoms.dequantize_hc import decode

_PATTERN = re.compile(r"^model\.language_model\._gguf_hc_final_(down|up)\.(weight_type|weight)$")


def run(weights, config):
    state = {}
    for name, tensor in weights:
        match = _PATTERN.fullmatch(name)
        if not match:
            yield name, tensor
            continue
        hidden, hc, rank = (config.get(k) for k in ("hidden_size", "hc_count", "hc_lowrank"))
        if any(type(x) is not int or x <= 0 for x in (hidden, hc, rank)):
            raise ValueError("invalid final HC dimensions")
        part, kind = match.groups()
        current = state.setdefault(part, {})
        if kind in current:
            raise ValueError("duplicate final HC tensor or type")
        if kind == "weight_type":
            if (not isinstance(tensor, torch.Tensor) or tensor.numel() != 1
                or tensor.dtype not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)):
                raise ValueError("invalid final HC quantization type scalar")
            current[kind] = int(tensor.item())
            if current[kind] not in (8, 13):
                raise ValueError("unsupported final HC quantization type")
            continue
        if "weight_type" not in current:
            raise ValueError("final HC type must precede data")
        current[kind] = True
        width, rows = ((hidden * hc, rank) if part == "down" else (rank, hidden * hc))
        target = f"model.language_model.hyper_connection_mixer.input_mix_weight_{part}.weight"
        yield target, decode(tensor, current["weight_type"], rows, width)
    if state and (set(state) != {"down", "up"} or any(set(v) != {"weight_type", "weight"} for v in state.values())):
        raise ValueError("incomplete final HC projection pair")
