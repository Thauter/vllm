"""Read the Qwen4 PLE shard identity and IQ4_NL tensor shape."""
import os
from pathlib import Path
from gguf import GGUFReader, GGMLQuantizationType

def read_second(path):
    path = os.fspath(path)
    before = os.stat(path)
    reader = GGUFReader(path)
    def field(name):
        result = reader.get_field(name)
        if result is None:
            raise ValueError(f"missing GGUF field: {name}")
        return int(result.contents())
    tensors = [x for x in reader.tensors if x.name == "per_layer_token_embd.weight"]
    if len(tensors) != 1:
        raise ValueError("expected exactly one PLE table")
    tensor = tensors[0]
    shape = [int(x) for x in tensor.shape]
    if tensor.tensor_type != GGMLQuantizationType.IQ4_NL or len(shape) != 2 or shape[0] != 128:
        raise ValueError("expected an IQ4_NL table with 128 values per row")
    if tensor.n_bytes != shape[1] * 72:
        raise ValueError("PLE tensor packed size is incorrect")
    after = os.stat(path)
    identity = lambda stat: (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    if identity(before) != identity(after):
        raise RuntimeError("second GGUF shard changed during header read")
    return {
        "path": path, "name": Path(path).name, "rows": shape[1],
        "split_no": field("split.no"), "split_count": field("split.count"),
        "split_tensors": field("split.tensors.count"), "fingerprint": identity(before),
    }
