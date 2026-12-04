"""Validate the permitted compilation and graph mode of a GGUF forward."""

from vllm.config.compilation import CompilationMode, CUDAGraphMode

DECODE_GRAPH_MAX_CONTEXT = 9216


def allows(config, *, decode_graphs: bool) -> bool:
    expected = CUDAGraphMode.FULL_DECODE_ONLY if decode_graphs else CUDAGraphMode.NONE
    return config.mode == CompilationMode.NONE and config.cudagraph_mode == expected
