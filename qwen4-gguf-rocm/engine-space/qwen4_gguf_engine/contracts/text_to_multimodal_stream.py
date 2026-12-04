"""Pass the verified text stream and local projector to the mmproj adapter."""

from collections.abc import Iterable
from pathlib import Path

import torch


def prepare(mmproj: Path, model_config) -> dict:
    from qwen4_gguf_mmproj.integration import prepare_vision

    config_path = Path(model_config.model) / "config.json"
    return prepare_vision(str(mmproj), str(config_path))


def combine(
    text: Iterable[tuple[str, torch.Tensor]], plan: dict
) -> Iterable[tuple[str, torch.Tensor]]:
    from qwen4_gguf_mmproj.integration import combined_weights

    return combined_weights(text, plan)
