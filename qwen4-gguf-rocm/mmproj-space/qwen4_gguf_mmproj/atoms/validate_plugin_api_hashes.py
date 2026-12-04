"""Reject plugin source files that differ from the tested upstream commit."""

_EXPECTED = {
    "weights_adapter/qwen3_5.py": (
        "ed19007102c518a50e89a92fa2084c4034980f59aabd0881ce13df78df1fa2d5"
    ),
    "weight_utils.py": (
        "03cdf368cc6fc58b4751f7471dd1d89a27647b4266e8a5bda30ed857de61df9d"
    ),
    "weights_adapter/base.py": (
        "899b76daac1cd263e606b96474df53353da55101e3bb61edc12e66aacaf6923f"
    ),
    "loader.py": "8c80ecb5fadecf60c603274ceeb3cd84500a8c6f915ea52b86d307e4775f2b2f",
}


def validate(hashes: dict[str, str]) -> None:
    if hashes != _EXPECTED:
        raise RuntimeError("GGUF plugin API source differs from the tested baseline")
