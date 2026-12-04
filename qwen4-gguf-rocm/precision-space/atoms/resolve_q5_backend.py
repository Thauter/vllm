"""Resolve the verified but unstable plugin interface; no global registration."""
import importlib
import importlib.metadata
import inspect


def resolve_q5_backend():
    try:
        version = importlib.metadata.version("vllm-gguf-plugin")
        if version != "0.0.5":
            raise RuntimeError(f"unsupported vllm-gguf-plugin version: {version}")
        module = importlib.import_module(
            "vllm_gguf_plugin.triton.dequantize.k_quant.q5_k"
        )
        function = getattr(module, "ggml_dequantize_q5_k_triton")
        signature = inspect.signature(function)
        if tuple(signature.parameters) != ("W", "m", "n", "dtype"):
            raise RuntimeError(f"unsupported Q5_K plugin signature: {signature}")
        return function
    except (ImportError, AttributeError, ValueError, TypeError) as error:
        raise RuntimeError("verified Q5_K Triton backend unavailable") from error
