"""Handoff: unique encoded PLE rows to CPU decoder, restoring original order."""
from qwen4_ple.atoms.decode_iq4_nl import decode_row
from qwen4_ple.atoms.unique_ids import unique_ids
from qwen4_ple.contracts.metadata_to_rows import read


def gather(path: str, indices: list[int]) -> list[list[float]]:
    unique, inverse = unique_ids(indices)
    values = [decode_row(row) for row in read(path, unique)]
    # Return independent rows as the previous decoder did.
    return [list(values[position]) for position in inverse]
