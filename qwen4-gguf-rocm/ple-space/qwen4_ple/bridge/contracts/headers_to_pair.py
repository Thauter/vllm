"""Handoff: both GGUF shard headers to strict Qwen4 PLE pair validation."""
import os
from ..atoms.read_first import read_first
from ..atoms.read_second import read_second
from ..atoms.validate_pair import validate

def read_pair(first_path, second_path):
    if os.path.dirname(os.path.abspath(first_path)) != os.path.dirname(os.path.abspath(second_path)):
        raise ValueError("GGUF shards must come from the same directory")
    return validate(read_first(first_path), read_second(second_path))
