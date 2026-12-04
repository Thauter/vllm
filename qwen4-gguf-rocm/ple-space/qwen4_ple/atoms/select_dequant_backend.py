"""Choose explicit CPU/GPU/auto dequantization; do not hide runtime failures."""
import torch


def select_backend(requested: str, device: torch.device) -> str:
    if requested not in ("cpu", "gpu", "auto"):
        raise ValueError("backend must be cpu, gpu or auto")
    if requested == "cpu":
        return "cpu"
    if device.type != "cuda" or not torch.cuda.is_available():
        if requested == "gpu":
            raise ValueError("GPU dequantization requires a CUDA/ROCm input device")
        return "cpu"
    try:
        from vllm_gguf_plugin import ops
        getattr(ops, "ggml_dequantize")
    except (ImportError, OSError, AttributeError):
        if requested == "gpu":
            raise
        return "cpu"
    return "gpu"
