"""Deduplicate a bounded batch and return indices for restoring original order."""


def unique_ids(indices: list[int]) -> tuple[list[int], list[int]]:
    if len(indices) > 8192:
        raise ValueError("at most 8192 rows may be requested per call")
    if any(type(index) is not int for index in indices):
        raise ValueError("row indices must be integers")
    unique, inverse, positions = [], [], {}
    for index in indices:
        if index not in positions:
            positions[index] = len(unique)
            unique.append(index)
        inverse.append(positions[index])
    return unique, inverse
