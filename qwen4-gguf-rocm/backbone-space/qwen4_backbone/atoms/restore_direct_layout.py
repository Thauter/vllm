"""Restore checkpoint layout for shared gates and zero-centred attention norms."""

import torch


def restore(name: str, weight: torch.Tensor) -> torch.Tensor:
    if name.endswith(".mlp.shared_expert_gate.weight"):
        if weight.ndim != 1 or weight.dtype != torch.float32:
            raise ValueError(f"Expected one F32 shared expert gate row: {name}")
        return weight.unsqueeze(0)
    if name.endswith(
        (
            ".self_attn.q_norm.weight",
            ".self_attn.k_norm.weight",
            ".indexer.q_layernorm.weight",
            ".indexer.k_layernorm.weight",
        )
    ):
        if weight.ndim != 1 or weight.dtype != torch.float32:
            raise ValueError(f"Expected an F32 attention norm: {name}")
        return weight - 1
    return weight
