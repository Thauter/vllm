"""Handoff: GGUF metadata and packed tensor to aligned projection slices."""

from qwen4_mtp.atoms.q5_k_projection_layout import q5_k_projection_layout
from qwen4_mtp.atoms.split_q5_tensor import split_q5_tensor


def run(record, packed, text_config):
    layout = q5_k_projection_layout(record, text_config)
    return split_q5_tensor(packed, layout["rows"], layout["half_bytes"])
