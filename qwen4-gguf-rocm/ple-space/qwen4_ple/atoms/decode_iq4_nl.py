"""Decode one 128-value IQ4_NL row using the GGML block definition.

Input: 72 bytes (four 18-byte IQ4_NL blocks).
Output: 128 floats in tensor order. Error: ValueError for incorrect length.
"""
import struct

_CODEBOOK = (-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113)


def decode_row(row: bytes) -> list[float]:
    if len(row) != 72:
        raise ValueError("an IQ4_NL PLE row must be 72 bytes")
    result = []
    for start in range(0, 72, 18):
        scale = struct.unpack_from("<e", row, start)[0]
        packed = row[start + 2:start + 18]
        result.extend(scale * _CODEBOOK[value & 15] for value in packed)
        result.extend(scale * _CODEBOOK[value >> 4] for value in packed)
    return result
