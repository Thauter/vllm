"""Classify an environment against the one recorded during development."""
BASELINE = {
    "python": "3.12.15",
    "machine": "x86_64",
    "torch": "2.12.0+git6bbd260",
    "vllm": "0.30.0+rocm723",
    "transformers": "5.12.1",
    "gguf": "0.19.0",
    "vllm-gguf-plugin": "0.0.5",
}

def evaluate(versions: dict[str, str | None]) -> dict:
    differences = {
        key: {"expected": expected, "actual": versions.get(key)}
        for key, expected in BASELINE.items() if versions.get(key) != expected
    }
    return {
        "baseline_match": not differences,
        "differences": differences,
        "qwen4_inference_verified": False,
        "qwen4_mtp_verified": False,
        "note": "A version match is only a preflight and never proves correctness or GPU compatibility.",
    }
