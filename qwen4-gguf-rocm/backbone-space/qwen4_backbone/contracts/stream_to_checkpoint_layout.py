"""Convert mapped GGUF stream entries into the layout expected by vLLM."""

from collections.abc import Iterable, Iterator

import torch

from ..atoms.restore_direct_layout import restore as restore_direct
from ..atoms.restore_gdn_layout import restore as restore_gdn


def restore(
    weights: Iterable[tuple[str, torch.Tensor]], text_config
) -> Iterator[tuple[str, torch.Tensor]]:
    pending: dict[str, int] = {}
    for name, value in weights:
        if ".linear_attn._gguf_" not in name:
            yield name, restore_direct(name, value)
            continue
        if name.endswith(".weight_type"):
            target = name.removesuffix("_type")
            if target in pending or value.numel() != 1:
                raise ValueError(f"Invalid GGUF weight type entry: {name}")
            pending[target] = int(value.item())
            continue
        for target, restored, qtype in restore_gdn(
            name,
            value,
            nkey=text_config.linear_num_key_heads,
            nvalue=text_config.linear_num_value_heads,
            key_width=text_config.linear_key_head_dim,
            value_width=text_config.linear_value_head_dim,
            hidden_size=text_config.hidden_size,
            conv_width=text_config.linear_conv_kernel_dim,
            qtype=pending.pop(name, None),
        ):
            if qtype is not None:
                yield target + "_type", torch.tensor(qtype)
            yield target, restored
    if pending:
        raise ValueError(f"Missing GGUF weights for {sorted(pending)}")
