"""Handoff: validate final HC projection metadata and select temporary name."""
from qwen4_text.atoms.map_final_hc import map_final_hc


def run(record, config):
    return map_final_hc(record, config)
