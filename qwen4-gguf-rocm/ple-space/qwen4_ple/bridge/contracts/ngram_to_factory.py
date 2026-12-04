"""Construct a private NGram subclass using the fork's explicit embedding hook."""

import os

import torch

from ..atoms.validate_buffer_weights import validate_weights
from .metadata_to_buffers import load as load_metadata


def bind_ngram_class(
    base_class,
    first_path,
    second_path,
    metadata,
    dtype,
    backend,
    batch_size,
    gather_factory,
    scope_is_active,
    *,
    decode_graphs=False,
):
    import inspect

    if "embedding_factory" not in inspect.signature(base_class.__init__).parameters:
        raise RuntimeError("unsupported vLLM NGram constructor: embedding hook missing")

    def factory(vocab_size, embedding_dim, *, padding_size, prefix):
        if (
            vocab_size != metadata["rows"]
            or embedding_dim != 128
            or padding_size != 512
        ):
            raise ValueError("vLLM PLE constructor disagrees with validated GGUF")
        module = gather_factory(
            second_path,
            dtype=dtype,
            tensor_parallel_size=1,
            backend=backend,
            batch_size=batch_size,
        )
        if not isinstance(module, torch.nn.Module) or list(module.parameters()):
            raise ValueError("PLE factory must return a module without a dense table")
        if (
            getattr(module, "embedding_dim", None) != 128
            or getattr(module, "params_dtype", None) != dtype
        ):
            raise ValueError("PLE factory returned an incompatible embedding")
        if os.path.realpath(getattr(module, "path", "")) != os.path.realpath(
            second_path
        ):
            raise ValueError("PLE factory points to a different GGUF shard")
        return module

    def load_weights(self, weights):
        checked = validate_weights(weights)
        expected = {
            "layer_multipliers": metadata["multipliers"],
            "ngram_heads_offsets": metadata["offsets"],
            "ngram_heads_vocab_sizes": metadata["sizes"],
        }
        for name, value in checked:
            if value.detach().cpu().tolist() != expected[name]:
                raise ValueError(
                    f"PLE hash buffer disagrees with validated GGUF: {name}"
                )
        return base_class.load_weights(self, checked)

    def initialize(
        self,
        config,
        embedding_dim,
        ple_dense_layer_id,
        max_total_tokens,
        max_num_reqs,
        prefix,
        layer_name,
    ):
        if not scope_is_active():
            raise RuntimeError("experimental PLE construction scope has closed")
        if ple_dense_layer_id != 0:
            raise ValueError("only the validated first PLE table is supported")
        if (
            type(max_total_tokens) is not int
            or max_total_tokens <= 0
            or type(max_num_reqs) is not int
            or max_num_reqs <= 0
        ):
            raise ValueError("PLE workspace dimensions must be positive integers")
        fields = ("ngram_size", "heads_per_ngram", "eos_token_id")
        if any(int(getattr(config, key)) != metadata[key] for key in fields):
            raise ValueError("vLLM PLE config disagrees with GGUF")
        if int(embedding_dim) != metadata["embedding_width"]:
            raise ValueError("vLLM PLE embedding size disagrees with GGUF")
        for path, expected in (
            (first_path, metadata["fingerprint"]),
            (second_path, metadata["second_fingerprint"]),
        ):
            stat = os.stat(path)
            fingerprint = (
                stat.st_dev,
                stat.st_ino,
                stat.st_size,
                stat.st_mtime_ns,
                stat.st_ctime_ns,
            )
            if fingerprint != expected:
                raise RuntimeError("GGUF shard changed before construction")
        base_class.__init__(
            self,
            config,
            embedding_dim,
            ple_dense_layer_id,
            max_total_tokens,
            max_num_reqs,
            prefix,
            layer_name,
            embedding_factory=factory,
        )
        load_metadata(self, metadata)

    def forward(self, *args, **kwargs):
        input_ids = args[0] if args else kwargs.get("input_ids")
        if (
            not decode_graphs
            and isinstance(input_ids, torch.Tensor)
            and input_ids.is_cuda
            and torch.cuda.is_current_stream_capturing()
        ):
            raise RuntimeError("GGUF PLE disk lookup cannot run inside a GPU graph")
        return base_class.forward(self, *args, **kwargs)

    return type(
        "ExperimentalQwen4PLEEmbedding",
        (base_class,),
        {"__init__": initialize, "load_weights": load_weights, "forward": forward},
    )
