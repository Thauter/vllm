"""Validate the complete mapped plugin stream against GGUF metadata."""

import torch


def validate(entries, source_map, records):
    by_name = {item["name"]: item for item in records}
    expected = {}
    for source, target in source_map.items():
        typ = int(by_name[source]["type"])
        shape = list(by_name[source]["shape"])
        if typ == 13:
            if shape[0] % 256:
                raise ValueError("Q5_K width is not block-aligned")
            shape[0] = shape[0] // 256 * 176
        expected[target] = ("weight", typ, tuple(reversed(shape)))
        if typ not in (0, 1, 30):
            type_name = target.replace("weight", "weight_type")
            if type_name in expected:
                raise ValueError("duplicate mapped sidecar")
            expected[type_name] = ("type", typ, ())
    seen = {}
    for name, value in entries:
        if name not in expected or name in seen or not isinstance(value, torch.Tensor):
            raise ValueError(f"unexpected or duplicate MTP block stream entry: {name}")
        kind, typ, shape = expected[name]
        if kind == "weight" and tuple(value.shape) != shape:
            raise ValueError(f"invalid MTP block tensor shape: {name}")
        if kind == "type":
            if (
                value.numel() != 1
                or value.dtype not in (torch.int32, torch.int64)
                or value.item() != typ
            ):
                raise ValueError(f"invalid MTP quantization sidecar: {name}")
        elif typ == 0 and value.dtype != torch.float32:
            raise ValueError(f"expected F32 MTP data: {name}")
        elif typ == 30 and value.dtype != torch.bfloat16:
            raise ValueError(f"expected BF16 MTP data: {name}")
        elif typ not in (0, 1, 30) and value.dtype != torch.uint8:
            raise ValueError(f"expected packed MTP data: {name}")
        if (
            kind == "weight"
            and typ in (0, 1, 30)
            and not torch.isfinite(value).all().item()
        ):
            raise ValueError(f"nonfinite MTP block tensor: {name}")
        seen[name] = value
    if set(seen) != set(expected):
        raise ValueError("incomplete MTP block stream")
    return list(seen.items())
