"""Handoff: temporary GGUF MTP projection to vLLM AMD MTP parameter names.

Input must be exactly a validated Q5_K projection and sidecar. Both halves are
prepared before output; this is a projection-only subset, not a draft loader.
"""

from qwen4_mtp.contracts.stream_to_typed_projection import run as checked_stream
from qwen4_mtp.contracts.typed_projection_to_splits import run as split


def run(weights, record, text_config):
    weight_type, packed = checked_stream(weights)
    embedding, hidden = split(record, packed, text_config)
    return [
        ("mtp.fc_embedding.weight_type", weight_type.clone()),
        ("mtp.fc_embedding.weight", embedding),
        ("mtp.fc_hidden.weight_type", weight_type.clone()),
        ("mtp.fc_hidden.weight", hidden),
    ]
