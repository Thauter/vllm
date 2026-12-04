"""Pass validated Q5_K MTP layout and packed bytes to the inverse row split."""

from qwen4_mtp.atoms.q5_k_projection_layout import q5_k_projection_layout
from qwen4_mtp.atoms.split_packed_rows import split_packed_rows


def run(record, data, text_config):
    layout = q5_k_projection_layout(record, text_config)
    return split_packed_rows(data, layout["rows"], layout["half_bytes"])
