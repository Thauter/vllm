"""Handoff: validate an HC tensor record and map it to temporary stream name."""
from qwen4_text.atoms.map_hc import map_hc


def run(record, config):
    return map_hc(record, config)
