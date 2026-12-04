"""Read one explicitly named tensor's metadata and bytes from a GGUF file."""


def read_tensor_bytes(path, name):
    import gguf

    reader = gguf.GGUFReader(path)
    matches = [tensor for tensor in reader.tensors if tensor.name == name]
    if len(matches) != 1:
        raise ValueError("expected exactly one GGUF tensor with the requested name")
    tensor = matches[0]
    return (
        {
            "name": tensor.name,
            "shape": [int(n) for n in tensor.shape],
            "type": str(tensor.tensor_type),
            "shard": path,
        },
        tensor.data.tobytes(),
    )
