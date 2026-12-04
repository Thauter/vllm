"""Handoff: GGUF iterator entries to a checked packed projection and type."""

from qwen4_mtp.atoms.read_mtp_projection_stream import read_stream


def run(weights):
    return read_stream(weights)
