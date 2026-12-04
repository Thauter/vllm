"""Handoff: guarded plugin runtime -> installed vLLM vision API source guard."""

from qwen4_gguf_mmproj.atoms.read_vllm_api_hashes import read
from qwen4_gguf_mmproj.atoms.validate_vllm_api_hashes import validate
from qwen4_gguf_mmproj.contracts.plugin_hashes_to_guard import check as check_plugin


def check():
    check_plugin()
    validate(read())
