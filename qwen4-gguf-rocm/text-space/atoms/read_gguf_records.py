"""Read metadata from explicit GGUF shards; never materialize tensor values."""
def read_gguf_records(paths):
    import gguf
    if not paths:
        raise ValueError("at least one GGUF backbone shard is required")
    records = []
    for path in paths:
        reader = gguf.GGUFReader(path)
        records.extend({"name": t.name, "shape": [int(x) for x in t.shape],
                        "type": t.tensor_type.name, "path": path}
                       for t in reader.tensors)
    return records
