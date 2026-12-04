"""Undo Qwen4 GGUF's V-head tiling while retaining Q8_0 blocks."""

from collections.abc import Iterator

import gguf
import torch

_Q8 = int(gguf.GGMLQuantizationType.Q8_0)
_Q8_ELEMENTS, _Q8_BYTES = gguf.GGML_QUANT_SIZES[gguf.GGMLQuantizationType.Q8_0]


def restore(
    name: str,
    weight: torch.Tensor,
    *,
    nkey: int,
    nvalue: int,
    key_width: int,
    value_width: int,
    hidden_size: int,
    conv_width: int,
    qtype: int | None,
) -> Iterator[tuple[str, torch.Tensor, int | None]]:
    prefix, _, key = name.partition("_gguf_")
    if not key or min(nkey, nvalue, key_width, value_width) <= 0 or nvalue % nkey:
        raise ValueError(f"Invalid GGUF GDN geometry: {name}")
    groups = nvalue // nkey
    qk_channels = 2 * nkey * key_width
    v_channels = nvalue * value_width

    def untile(tiled: torch.Tensor, axis: int, width: int) -> torch.Tensor:
        indices = torch.arange(nvalue * width, device=tiled.device)
        order = indices.reshape(groups, nkey, width).transpose(0, 1).reshape(-1)
        return tiled.index_select(axis, order)

    def check(shape: tuple[int, ...], packed: bool) -> None:
        if tuple(weight.shape) != shape or (
            (qtype != _Q8 or weight.dtype != torch.uint8)
            if packed
            else (qtype is not None or weight.dtype != torch.float32)
        ):
            raise ValueError(f"Invalid GGUF GDN weight {name}: {weight.shape}, {qtype}")

    if key in {"qkvz.weight", "ba.weight"}:
        if hidden_size % _Q8_ELEMENTS:
            raise ValueError("Q8_0 input must align to block size")
        length = qk_channels + 2 * v_channels if key == "qkvz.weight" else 2 * nvalue
        check((length, hidden_size // _Q8_ELEMENTS * _Q8_BYTES), True)
        if key == "qkvz.weight":
            qk, v, z = weight.split((qk_channels, v_channels, v_channels), dim=0)
            qkv = torch.cat((qk, untile(v, 0, value_width)))
            yield prefix + "in_proj_qkv.weight", qkv, qtype
            yield prefix + "in_proj_z.weight", untile(z, 0, value_width), qtype
        else:
            beta, alpha = weight.chunk(2, dim=0)
            yield prefix + "in_proj_b.weight", untile(beta, 0, 1), qtype
            yield prefix + "in_proj_a.weight", untile(alpha, 0, 1), qtype
    elif key == "out.weight":
        if value_width % _Q8_ELEMENTS:
            raise ValueError("V head must span whole Q8_0 blocks")
        blocks = value_width // _Q8_ELEMENTS
        check((hidden_size, nvalue * blocks * _Q8_BYTES), True)
        reordered = untile(weight.reshape(hidden_size, -1, _Q8_BYTES), 1, blocks)
        yield prefix + "out_proj.weight", reordered.flatten(1), qtype
    elif key == "conv.weight":
        check((qk_channels + v_channels, conv_width), False)
        qk, v = weight.split((qk_channels, v_channels), dim=0)
        yield (
            prefix + "conv1d.weight",
            torch.cat((qk, untile(v, 0, value_width))).unsqueeze(1),
            None,
        )
    elif key == "dt.bias":
        check((nvalue,), False)
        yield prefix + "dt_bias", untile(weight, 0, 1), None
    elif key == "a":
        check((nvalue,), False)
        if not bool((torch.isfinite(weight) & (weight < 0)).all()):
            raise ValueError("Expected finite negative -exp(A_log) values")
        yield prefix + "A_log", untile((-weight).log(), 0, 1), None
    else:
        raise ValueError(f"Unknown GGUF GDN tensor: {name}")
