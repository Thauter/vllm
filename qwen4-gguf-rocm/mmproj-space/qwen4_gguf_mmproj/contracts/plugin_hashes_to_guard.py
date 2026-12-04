"""Handoff: tested runtime -> installed plugin API source guard."""

from qwen4_gguf_mmproj.atoms.read_plugin_api_hashes import read
from qwen4_gguf_mmproj.atoms.validate_plugin_api_hashes import validate
from qwen4_gguf_mmproj.contracts.runtime_versions_to_guard import (
    check as check_versions,
)


def check():
    check_versions()
    validate(read())
