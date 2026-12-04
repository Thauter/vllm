"""Handoff: validate HC norm metadata and select temporary name."""
from qwen4_text.atoms.map_hc_norm import map_hc_norm


def run(record, config):
    return map_hc_norm(record, config)
