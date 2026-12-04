"""Handoff: requested decoder mode and input device -> backend selection."""
from qwen4_ple.atoms.select_dequant_backend import select_backend


def choose(requested, device):
    return select_backend(requested, device)
