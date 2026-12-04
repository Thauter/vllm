"""Reject runtime distributions outside the verified compatibility baseline."""


def validate(versions: dict[str, str]) -> None:
    expected = {
        "vllm": "0.30.0+rocm723",
        "vllm-gguf-plugin": "0.0.5",
        "gguf": "0.19.0",
        "torch": "2.12.0+git6bbd260",
    }
    for name, value in expected.items():
        if versions.get(name) != value:
            raise RuntimeError(
                f"unsupported {name} version {versions.get(name)!r}; expected {value!r}"
            )
