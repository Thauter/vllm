"""Interleave two fixed-width packed halves to reconstruct complete rows."""


def join_packed_rows(left, right, rows, half_bytes):
    if not isinstance(left, bytes) or not isinstance(right, bytes):
        raise TypeError("packed halves must be bytes")
    if any(
        not isinstance(x, int) or isinstance(x, bool) or x <= 0
        for x in (rows, half_bytes)
    ):
        raise ValueError("rows and half width must be positive integers")
    expected = rows * half_bytes
    if len(left) != expected or len(right) != expected:
        raise ValueError("packed half lengths disagree with the projection layout")
    output = bytearray(expected * 2)
    for row in range(rows):
        source = row * half_bytes
        dest = row * 2 * half_bytes
        output[dest : dest + half_bytes] = left[source : source + half_bytes]
        output[dest + half_bytes : dest + 2 * half_bytes] = right[
            source : source + half_bytes
        ]
    return bytes(output)
