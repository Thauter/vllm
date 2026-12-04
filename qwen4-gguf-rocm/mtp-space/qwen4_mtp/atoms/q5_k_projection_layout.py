"""Validate one Qwen4 GGUF MTP projection and describe its packed row layout."""


def q5_k_projection_layout(record, text_config):
    hidden = text_config.get("hidden_size")
    layers = text_config.get("num_hidden_layers")
    if (
        not isinstance(hidden, int)
        or isinstance(hidden, bool)
        or hidden <= 0
        or hidden % 256
        or not isinstance(layers, int)
        or isinstance(layers, bool)
        or layers < 0
    ):
        raise ValueError("invalid hidden size or backbone layer count")
    if record.get("name") != f"blk.{layers}.nextn.eh_proj.weight":
        raise ValueError("MTP projection does not belong to the expected block")
    if record.get("shape") != [2 * hidden, hidden] or str(record.get("type")) != "13":
        raise ValueError("expected [2H,H] GGUF Q5_K projection")
    # GGML Q5_K packs 256 values into 176 bytes, and Q/K halves
    # must each start on a quantization-block boundary.
    return {"rows": hidden, "half_bytes": (hidden // 256) * 176}
