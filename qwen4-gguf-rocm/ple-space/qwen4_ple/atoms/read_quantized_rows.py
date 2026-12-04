"""Read bounded IQ4_NL rows once each and return them in requested order."""
import os


def _fingerprint(stat_result):
    return (stat_result.st_dev, stat_result.st_ino, stat_result.st_size,
            stat_result.st_mtime_ns, stat_result.st_ctime_ns)


def read_rows(path: str, offset: int, total_rows: int, indices: list[int],
              expected_fingerprint: tuple | None = None) -> list[bytes]:
    if type(offset) is not int or type(total_rows) is not int or offset < 0 or total_rows <= 0:
        raise ValueError("invalid tensor bounds")
    if len(indices) > 8192:
        raise ValueError("at most 8192 rows may be requested per call")
    if any(type(index) is not int or index < 0 or index >= total_rows for index in indices):
        raise ValueError("row index is out of range")
    # Sort distinct IDs to coalesce only adjacent requested rows. The longest
    # read is bounded by 8192 * 72 bytes. Reconstruct original order afterwards.
    ordered = sorted(set(indices))
    chunks = []
    for index in ordered:
        if chunks and index == chunks[-1][-1] + 1:
            chunks[-1].append(index)
        else:
            chunks.append([index])
    with open(path, "rb") as source:
        before = _fingerprint(os.fstat(source.fileno()))
        if expected_fingerprint is not None and before != expected_fingerprint:
            raise RuntimeError("PLE shard changed after metadata validation")
        if before[2] < offset + total_rows * 72:
            raise ValueError("tensor data is truncated")
        decoded = {}
        for chunk in chunks:
            payload = os.pread(source.fileno(), 72 * len(chunk), offset + chunk[0] * 72)
            if len(payload) != 72 * len(chunk):
                raise OSError("short read while fetching PLE rows")
            for position, index in enumerate(chunk):
                decoded[index] = payload[position * 72:(position + 1) * 72]
        if (_fingerprint(os.fstat(source.fileno())) != before
                or _fingerprint(os.stat(path)) != before):
            raise RuntimeError("PLE shard changed while reading rows")
    return [decoded[index] for index in indices]
