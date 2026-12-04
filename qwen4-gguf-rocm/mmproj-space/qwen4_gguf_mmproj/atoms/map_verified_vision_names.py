"""Map a verified vision tensor set with the upstream Qwen3.5 mapper."""

from vllm_gguf_plugin.weights_adapter.qwen3_5 import build_qwen35_vision_mapper


def map_names(descriptors: list[dict]) -> dict[str, str]:
    names = [item["name"] for item in descriptors]
    mapped = build_qwen35_vision_mapper().apply_list(names)
    if len(mapped) != len(names) or any(
        not target or target == src for src, target in zip(names, mapped)
    ):
        raise ValueError("upstream candidate cannot map all vision names")
    if len(set(mapped)) != len(mapped):
        raise ValueError("candidate vision mapping contains collisions")
    return dict(zip(names, mapped))
