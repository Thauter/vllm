"""Opt-in scope for constructing isolated, table-free vLLM Qwen4 PLE objects."""
from contextlib import contextmanager
import torch
from vllm.models.qwen4_exp.amd import ple_layer
from .headers_to_pair import read_pair
from .ngram_to_factory import bind_ngram_class
from .model_to_optin_classes import make_classes

@contextmanager
def open_experimental_ple(first_path, second_path, gather_factory, *, dtype=torch.bfloat16,
                          backend="gpu", batch_size=256, tensor_parallel_size=1,
                          enforce_eager=False):
    if type(tensor_parallel_size) is not int or tensor_parallel_size != 1 or enforce_eager is not True:
        raise ValueError("experimental disk-backed PLE requires TP=1 and explicit eager mode")
    if dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise ValueError("unsupported PLE dtype")
    if backend not in ("cpu", "gpu", "auto") or type(batch_size) is not int or not 1 <= batch_size <= 8192:
        raise ValueError("unsupported PLE backend or batch size")
    if not callable(gather_factory):
        raise TypeError("a callable PLE gather factory is required")
    metadata = read_pair(first_path, second_path)
    active = True
    def is_active():
        return active
    bound = bind_ngram_class(ple_layer.Qwen4ExpNGramEmbedding, first_path, second_path,
                             metadata, dtype, backend, batch_size, gather_factory, is_active)

    def construct(config, *, max_total_tokens, max_num_reqs, prefix, layer_name):
        return bound(config, metadata["embedding_width"], 0,
                     max_total_tokens, max_num_reqs, prefix, layer_name)

    def model_classes():
        if not active:
            raise RuntimeError("experimental PLE construction scope has closed")
        return make_classes(bound)
    construct.model_classes = model_classes
    try:
        yield construct
    finally:
        active = False
