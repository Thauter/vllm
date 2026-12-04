"""Reject vLLM vision source files outside the tested baseline."""

_EXPECTED = {
    "models/qwen4_exp/amd/model.py": (
        "e9ee63d7921d1fba937a3674320225a1f914e668d5a2f91dbde11dfc70e2214e"
    ),
    "model_executor/models/qwen3_vl.py": (
        "22f02a1ee1faba276a93243d23ecada1094484e39e5bde79452d8a44f32238ba"
    ),
}


def validate(hashes: dict[str, str]) -> None:
    if hashes != _EXPECTED:
        raise RuntimeError("vLLM vision API source differs from the tested baseline")
