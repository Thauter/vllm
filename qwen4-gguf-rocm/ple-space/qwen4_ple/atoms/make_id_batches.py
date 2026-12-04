"""Partition a sequence of row IDs into bounded batches."""


def make_batches(indices: list[int], batch_size: int) -> list[list[int]]:
    if type(batch_size) is not int or not 1 <= batch_size <= 8192:
        raise ValueError("batch size must be in 1..8192")
    return [indices[start:start + batch_size] for start in range(0, len(indices), batch_size)]
