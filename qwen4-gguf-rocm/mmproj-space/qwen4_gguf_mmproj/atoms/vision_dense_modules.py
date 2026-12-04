"""Derive unquantized vLLM vision Linear module names from a checked plan."""


def modules(inventory: dict, mapping: dict[str, str]) -> list[str]:
    names = []
    for tensor in inventory["tensors"]:
        source = tensor["name"]
        if tensor["dtype"] != "BF16" or not source.endswith(".weight"):
            continue
        target = mapping[source]
        if not target.startswith("model.visual.") or not target.endswith(".weight"):
            raise ValueError(f"unexpected dense vision mapping: {source}")
        names.append(target.removeprefix("model.").removesuffix(".weight"))
    if len(names) != len(set(names)):
        raise ValueError("duplicate dense vision module")
    return sorted(names)
