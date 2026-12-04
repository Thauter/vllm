"""Read architecture and MTP tensor metadata; never read tensor values."""


def read_mtp_metadata(path):
    import gguf

    reader = gguf.GGUFReader(path)
    required = (
        "general.architecture",
        "qwen4exp.block_count",
        "qwen4exp.nextn_predict_layers",
    )
    values = {}
    for name in required:
        field = reader.get_field(name)
        if field is None:
            raise ValueError(f"missing GGUF field {name}")
        values[name] = field.contents()
    if values["general.architecture"] != "qwen4exp":
        raise ValueError("unexpected GGUF architecture")
    block_count = int(values["qwen4exp.block_count"])
    mtp_count = int(values["qwen4exp.nextn_predict_layers"])
    if mtp_count <= 0 or mtp_count > block_count:
        raise ValueError("invalid MTP layer count")
    first_mtp = block_count - mtp_count
    prefix = f"blk.{first_mtp}."
    return {
        "source": path,
        "block_count": block_count,
        "mtp_count": mtp_count,
        "first_mtp": first_mtp,
        "tensors": [
            {
                "name": tensor.name,
                "shape": [int(n) for n in tensor.shape],
                "type": str(tensor.tensor_type),
            }
            for tensor in reader.tensors
            if tensor.name.startswith(prefix)
        ],
    }
