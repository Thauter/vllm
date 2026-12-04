"""Split each fixed-width packed row into two byte-aligned halves."""


def split_packed_rows(data, rows, half_bytes):
    if not isinstance(data, bytes):
        raise TypeError("packed data must be bytes")
    if any(
        not isinstance(x, int) or isinstance(x, bool) or x <= 0
        for x in (rows, half_bytes)
    ):
        raise ValueError("rows and half width must be positive integers")
    if len(data) != rows * half_bytes * 2:
        raise ValueError("packed buffer length disagrees with the projection layout")
    left, right = bytearray(rows * half_bytes), bytearray(rows * half_bytes)
    for row in range(rows):
        source = row * 2 * half_bytes
        dest = row * half_bytes
        left[dest : dest + half_bytes] = data[source : source + half_bytes]
        right[dest : dest + half_bytes] = data[
            source + half_bytes : source + 2 * half_bytes
        ]
    return bytes(left), bytes(right)
