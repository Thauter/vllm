"""Reject missing, unknown, duplicate, wrongly shaped or unsupported tensors."""


def validate(descriptors: list[dict], specs: dict) -> None:
    actual = {}
    for tensor in descriptors:
        name = tensor["name"]
        if name in actual:
            raise ValueError(f"duplicate vision tensor: {name}")
        actual[name] = tensor
    if set(actual) != set(specs):
        missing = sorted(set(specs) - set(actual))
        unknown = sorted(set(actual) - set(specs))
        raise ValueError(
            f"vision tensor names mismatch; missing={missing}, unknown={unknown}"
        )
    for name, (shape, dtype) in specs.items():
        if actual[name]["shape"] != shape or actual[name]["dtype"] != dtype:
            raise ValueError(f"unsupported shape or dtype for {name}")
