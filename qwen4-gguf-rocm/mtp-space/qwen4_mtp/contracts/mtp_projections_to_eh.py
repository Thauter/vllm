"""Pass validated Q5_K MTP layout and packed halves to the row join."""

from qwen4_mtp.atoms.join_packed_rows import join_packed_rows
from qwen4_mtp.atoms.q5_k_projection_layout import q5_k_projection_layout


def run(record, embedding, hidden, text_config):
    layout = q5_k_projection_layout(record, text_config)
    return join_packed_rows(embedding, hidden, layout["rows"], layout["half_bytes"])
