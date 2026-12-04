"""Handoff: installed package versions -> tested runtime version guard."""

from qwen4_gguf_mmproj.atoms.read_runtime_versions import read
from qwen4_gguf_mmproj.atoms.validate_runtime_versions import validate


def check():
    validate(read())
