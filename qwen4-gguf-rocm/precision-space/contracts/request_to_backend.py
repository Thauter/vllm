"""Handoff: validated packed request to the verified plugin backend."""
from atoms.resolve_q5_backend import resolve_q5_backend
from atoms.validate_request import validate_request


def run(packed, quant_type, rows, width):
    checked, rows, width = validate_request(packed, quant_type, rows, width)
    return resolve_q5_backend(), checked, rows, width
