"""Build a strict expected Qwen3-VL-shaped GGUF tensor specification."""


def build(config: dict) -> dict[str, tuple[list[int], str]]:
    keys = (
        "depth",
        "hidden_size",
        "intermediate_size",
        "num_heads",
        "in_channels",
        "patch_size",
        "temporal_patch_size",
        "spatial_merge_size",
        "out_hidden_size",
        "num_position_embeddings",
    )
    if any(type(config.get(k)) is not int or config[k] <= 0 for k in keys):
        raise ValueError("missing or invalid Qwen4 vision dimensions")
    if (
        config.get("deepstack_visual_indexes") != []
        or config["temporal_patch_size"] != 2
    ):
        raise ValueError(
            "prototype supports exactly two temporal patches and no deepstack"
        )
    h, f, p, c, o = (
        config[k]
        for k in (
            "hidden_size",
            "intermediate_size",
            "patch_size",
            "in_channels",
            "out_hidden_size",
        )
    )
    m = h * config["spatial_merge_size"] ** 2
    specs = {}
    for layer in range(config["depth"]):
        prefix = f"v.blk.{layer}."
        for suffix, shape, dtype in (
            ("attn_out.bias", [h], "F32"),
            ("attn_out.weight", [h, h], "BF16"),
            ("attn_qkv.bias", [3 * h], "F32"),
            ("attn_qkv.weight", [h, 3 * h], "BF16"),
            ("ffn_down.bias", [h], "F32"),
            ("ffn_down.weight", [f, h], "BF16"),
            ("ffn_up.bias", [f], "F32"),
            ("ffn_up.weight", [h, f], "BF16"),
            ("ln1.bias", [h], "F32"),
            ("ln1.weight", [h], "F32"),
            ("ln2.bias", [h], "F32"),
            ("ln2.weight", [h], "F32"),
        ):
            specs[prefix + suffix] = (shape, dtype)
    specs.update(
        {
            "mm.0.bias": ([m], "F32"),
            "mm.0.weight": ([m, m], "BF16"),
            "mm.2.bias": ([o], "F32"),
            "mm.2.weight": ([m, o], "BF16"),
            "v.patch_embd.bias": ([h], "F32"),
            "v.patch_embd.weight": ([p, p, c, h], "F32"),
            "v.patch_embd.weight.1": ([p, p, c, h], "F32"),
            "v.position_embd.weight": ([h, config["num_position_embeddings"]], "F32"),
            "v.post_ln.bias": ([h], "F32"),
            "v.post_ln.weight": ([h], "F32"),
        }
    )
    return specs
