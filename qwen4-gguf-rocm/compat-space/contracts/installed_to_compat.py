"""Handoff: installed package versions to the baseline comparison."""
from atoms.read_versions import read_versions
from atoms.evaluate_versions import evaluate

def check() -> dict:
    return evaluate(read_versions())
