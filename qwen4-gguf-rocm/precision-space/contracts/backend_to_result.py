"""Handoff: validated backend request to checked FP32 result."""
from atoms.invoke_q5_backend import invoke_backend
from contracts.request_to_backend import run as prepare


def decode_q5_k(packed, quant_type, rows, width):
    function, checked, rows, width = prepare(packed, quant_type, rows, width)
    return invoke_backend(function, checked, rows, width)
