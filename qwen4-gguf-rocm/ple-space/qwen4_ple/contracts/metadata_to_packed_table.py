"""Use validated GGUF metadata to upload the packed PLE tensor."""

import torch

from qwen4_ple.atoms.read_ple_metadata import read_metadata
from qwen4_ple.atoms.upload_packed_table import upload


def load(path: str, device: torch.device) -> torch.Tensor:
    metadata = read_metadata(path)
    return upload(
        path, metadata["offset"], metadata["rows"], metadata["fingerprint"], device
    )
