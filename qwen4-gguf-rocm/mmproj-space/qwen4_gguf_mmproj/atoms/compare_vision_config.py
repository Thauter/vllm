"""Compare metadata and patch descriptors against an expected vision config."""


def compare(inventory: dict, expected: dict) -> list[str]:
    metadata = inventory["metadata"]
    pairs = {
        "clip.vision.embedding_length": "hidden_size",
        "clip.vision.feed_forward_length": "intermediate_size",
        "clip.vision.block_count": "depth",
        "clip.vision.attention.head_count": "num_heads",
        "clip.vision.patch_size": "patch_size",
        "clip.vision.spatial_merge_size": "spatial_merge_size",
        "clip.vision.projection_dim": "out_hidden_size",
    }
    issues = []
    for gguf_key, config_key in pairs.items():
        if config_key not in expected or metadata.get(gguf_key) != expected[config_key]:
            issues.append(f"{gguf_key} does not match vision_config.{config_key}")
    if metadata.get("general.architecture") != "clip":
        issues.append("GGUF architecture is not clip")
    if metadata.get("clip.projector_type") != "qwen3vl_merger":
        issues.append("GGUF projector is not qwen3vl_merger")
    image_size, patch_size = (
        metadata.get("clip.vision.image_size"),
        expected.get("patch_size"),
    )
    positions = expected.get("num_position_embeddings")
    if (
        not isinstance(image_size, int)
        or not isinstance(patch_size, int)
        or patch_size <= 0
        or image_size % patch_size
        or (image_size // patch_size) ** 2 != positions
    ):
        issues.append("image/patch grid does not match vision positional embeddings")
    deepstack = metadata.get("clip.vision.is_deepstack_layers")
    expected_deepstack = expected.get("deepstack_visual_indexes")
    if (
        not isinstance(deepstack, list)
        or not isinstance(expected_deepstack, list)
        or len(deepstack) != expected.get("depth")
        or [i for i, flag in enumerate(deepstack) if flag] != expected_deepstack
    ):
        issues.append("deepstack layer configuration does not match")
    temporal = expected.get("temporal_patch_size")
    patches = {item["name"]: item for item in inventory["patch_tensors"]}
    expected_shape = [
        expected.get("patch_size"),
        expected.get("patch_size"),
        expected.get("in_channels"),
        expected.get("hidden_size"),
    ]
    if type(temporal) is not int or temporal <= 0:
        issues.append("invalid temporal_patch_size")
    else:
        for i in range(temporal):
            name = "v.patch_embd.weight" + (f".{i}" if i else "")
            if name not in patches or patches[name]["shape"] != expected_shape:
                issues.append(f"missing or mismatched temporal patch tensor {name}")
    return issues
