"""Read Qwen4 PLE header data and split identity without reading model weights."""
import os
from pathlib import Path
from gguf import GGUFReader

def read_first(path):
    path = os.fspath(path)
    before = os.stat(path)
    reader = GGUFReader(path)
    def field(name):
        result = reader.get_field(name)
        if result is None:
            raise ValueError(f"missing GGUF field: {name}")
        return result.contents()
    result = {
        "path": path, "name": Path(path).name,
        "architecture": field("general.architecture"),
        "split_no": int(field("split.no")),
        "split_count": int(field("split.count")),
        "split_tensors": int(field("split.tensors.count")),
        "ngram_size": int(field("qwen4exp.ple.ngram_size")),
        "heads_per_ngram": int(field("qwen4exp.ple.heads_per_ngram")),
        "eos_token_id": int(field("qwen4exp.ple.eos_token_id")),
        "sizes": [int(x) for x in field("qwen4exp.ple.head_vocab_sizes")],
        "offsets": [int(x) for x in field("qwen4exp.ple.head_offsets")],
        "multipliers": [int(x) for x in field("qwen4exp.ple.layer_multipliers")],
    }
    after = os.stat(path)
    identity = lambda stat: (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    if identity(before) != identity(after):
        raise RuntimeError("first GGUF shard changed during header read")
    result["fingerprint"] = identity(before)
    return result
