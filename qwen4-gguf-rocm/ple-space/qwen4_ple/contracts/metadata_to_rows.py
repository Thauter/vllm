"""Handoff: stable validated GGUF metadata to bounded random-row reader."""
from qwen4_ple.atoms.read_ple_metadata import read_metadata
from qwen4_ple.atoms.read_quantized_rows import read_rows


def read(path: str, indices: list[int]) -> list[bytes]:
    metadata = read_metadata(path)
    return read_rows(path, metadata["offset"], metadata["rows"], indices,
                     expected_fingerprint=metadata["fingerprint"])
