"""Read validated PLE tensor metadata, caching only stable file identities."""
import os
from functools import lru_cache
from gguf import GGUFReader, GGMLQuantizationType


def _fingerprint(stat_result):
    return (stat_result.st_dev, stat_result.st_ino, stat_result.st_size,
            stat_result.st_mtime_ns, stat_result.st_ctime_ns)


@lru_cache(maxsize=8)
def _stable_metadata(path: str, fingerprint: tuple) -> tuple[int, int]:
    reader = GGUFReader(path)
    found = [tensor for tensor in reader.tensors if tensor.name == "per_layer_token_embd.weight"]
    if len(found) != 1:
        raise ValueError("expected exactly one per_layer_token_embd.weight tensor")
    tensor = found[0]
    shape = [int(value) for value in tensor.shape]
    if tensor.tensor_type != GGMLQuantizationType.IQ4_NL or len(shape) != 2 or shape[0] != 128:
        raise ValueError("expected an IQ4_NL tensor with 128 values per row")
    if tensor.n_bytes != shape[1] * 72:
        raise ValueError("tensor byte length does not match the IQ4_NL shape")
    if _fingerprint(os.stat(path)) != fingerprint:
        raise RuntimeError("PLE shard changed while reading metadata")
    return int(tensor.data_offset), shape[1]


def read_metadata(path: str) -> dict:
    path = os.fspath(path)
    fingerprint = _fingerprint(os.stat(path))
    offset, rows = _stable_metadata(path, fingerprint)
    return {"offset": offset, "rows": rows, "fingerprint": fingerprint}
