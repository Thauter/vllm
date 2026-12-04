"""Split K-quant expert stacks into the per-expert stream expected by vLLM."""
import re
import torch

_PATTERN = re.compile(
    r"^(model\.language_model\.layers\.(\d+)\.mlp\.experts\.)"
    r"0\.(gate|up|down)_proj\.(weight_type|weight)$"
)
# GGML K-quant block length = 256 logical elements, with these byte sizes.
_TYPES = {12: 144, 13: 176, 14: 210}

def run(weights, config):
    seen = {}
    layers = config["num_hidden_layers"]
    experts = config["num_experts"]
    intermediate = config["moe_intermediate_size"]
    hidden = config["hidden_size"]
    for name, tensor in weights:
        match = _PATTERN.fullmatch(name)
        if match is None:
            yield name, tensor
            continue
        prefix, layer_text, part, kind = match.groups()
        width = intermediate if part == "down" else hidden
        rows = hidden if part == "down" else intermediate
        if width <= 0 or width % 256:
            raise ValueError("K-quant expert input width must be block-aligned")
        layer = int(layer_text)
        if layer >= layers:
            raise ValueError("expert tensor belongs to an unsupported layer")
        key = (layer, part)
        state = seen.setdefault(key, {})
        if kind in state:
            raise ValueError("duplicate expert weight or type")
        if kind == "weight_type":
            if (not isinstance(tensor, torch.Tensor) or tensor.numel() != 1
                    or tensor.dtype not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)):
                raise ValueError("expert type must be an integer scalar")
            quant_type = int(tensor.item())
            allowed = (12, 13, 14) if part == "down" else (12, 13)
            if quant_type not in allowed:
                raise ValueError("expert tensor uses an unsupported K-quant type")
            if part in ("gate", "up"):
                other_type = seen.get((layer, "up" if part == "gate" else "gate"), {}).get("weight_type")
                if other_type is not None and other_type != quant_type:
                    raise ValueError("gate and up expert quantization types must match")
            state[kind] = quant_type
            # Plugin stores one quantization type per shard, independently of expert id.
            yield name, tensor
        else:
            quant_type = state.get("weight_type")
            if quant_type is None:
                raise ValueError("expert weight type must precede its data")
            packed_row = (width // 256) * _TYPES[quant_type]
            if (not isinstance(tensor, torch.Tensor) or tensor.dtype != torch.uint8
                    or tuple(tensor.shape) != (experts, rows, packed_row)):
                raise ValueError("invalid packed expert tensor dimensions or dtype")
            state[kind] = True
            for index, expert in enumerate(tensor.unbind(0)):
                yield prefix + f"{index}.{part}_proj.weight", expert
    for layer in {key[0] for key in seen}:
        if any(set(seen.get((layer, part), {})) != {"weight_type", "weight"}
               for part in ("gate", "up", "down")):
            raise ValueError(f"incomplete gate/up/down expert stream for layer {layer}")
