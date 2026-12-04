"""Validate and transform a mapped vision weight stream.

The stream is validated tensor by tensor; an incomplete or invalid later input
raises after earlier tensors may already have been yielded. Consumers must not
treat this as an atomic model update.
"""

import torch


def transform(weights, descriptors: list[dict], name_map: dict):
    expected = {name_map[item["name"]]: item for item in descriptors}
    if len(expected) != len(descriptors):
        raise ValueError("duplicate mapped vision tensor name")
    seen = set()
    patches = {}
    key = "model.visual.patch_embed.proj.weight"
    for name, weight in weights:
        if name not in expected or name in seen:
            raise ValueError(f"unexpected or duplicate vision weight: {name}")
        item = expected[name]
        dtype = {"F32": torch.float32, "BF16": torch.bfloat16}.get(item["dtype"])
        if (
            dtype is None
            or weight.dtype != dtype
            or list(weight.shape) != list(reversed(item["shape"]))
        ):
            raise ValueError(f"unsupported vision weight shape or dtype: {name}")
        seen.add(name)
        if name == key or name == key + ".1":
            patches[name] = weight
            if key in patches and key + ".1" in patches:
                yield key, torch.stack([patches[key], patches[key + ".1"]], dim=2)
            continue
        yield name, weight
    if seen != set(expected):
        raise ValueError(
            f"incomplete vision weight stream: {sorted(set(expected) - seen)}"
        )
    if set(patches) != {key, key + ".1"}:
        raise ValueError("missing temporal patch slice")
