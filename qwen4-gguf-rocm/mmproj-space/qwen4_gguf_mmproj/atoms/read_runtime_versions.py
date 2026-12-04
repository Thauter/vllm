"""Read installed distribution versions needed by the tested plugin contract."""

from importlib.metadata import PackageNotFoundError, version


def read() -> dict[str, str]:
    result = {}
    for name in ("vllm", "vllm-gguf-plugin", "gguf", "torch"):
        try:
            result[name] = version(name)
        except PackageNotFoundError as error:
            raise RuntimeError(f"required distribution is missing: {name}") from error
    return result
