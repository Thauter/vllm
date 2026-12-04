"""Reject nonempty backbone until an independently validated text adapter exists."""

from gguf import GGUFReader


def require_empty(paths):
    for path in paths:
        if GGUFReader(str(path)).tensors:
            raise ValueError("vision-only prototype refuses nonempty text backbone")
