"""Reject runtime distributions outside the verified compatibility baseline."""

import re


def validate(versions: dict[str, str]) -> None:
    vllm_version = versions.get("vllm")
    if vllm_version != "0.30.0+rocm723" and not (
        isinstance(vllm_version, str)
        and re.fullmatch(r"0\.30\.0\+rocm723\.thauter\.[0-9a-f]{9,}", vllm_version)
    ):
        raise RuntimeError(f"unsupported vllm version {vllm_version!r}")

    expected = {
        "vllm-gguf-plugin": ("0.0.5", "0.0.5+pairedq8", "0.0.5+pairedq8.outputwide"),
        "gguf": ("0.19.0",),
        "torch": ("2.12.0+git6bbd260",),
    }
    for name, values in expected.items():
        if versions.get(name) not in values:
            raise RuntimeError(
                f"unsupported {name} version {versions.get(name)!r}. "
                f"Expected one of {values!r}"
            )
