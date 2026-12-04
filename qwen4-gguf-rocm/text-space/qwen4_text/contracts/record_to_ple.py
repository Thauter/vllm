"""Handoff: validate a PLE tensor record and select its stream destination."""
from qwen4_text.atoms.map_ple import map_ple


def run(record, config):
    return map_ple(record, config)
