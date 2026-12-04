"""Build the checked instance-local GGUF PLE factory for the fork's loader."""

import torch

from qwen4_ple.atoms.execution_mode import allows
from vllm.models.qwen4_exp.amd.ple_layer import Qwen4ExpNGramEmbedding

from .headers_to_pair import read_pair
from .ngram_to_factory import bind_ngram_class


def build(
    first_path,
    second_path,
    vllm_config,
    gather_factory,
    *,
    dtype=torch.bfloat16,
    backend="gpu",
    batch_size=256,
    decode_graphs=False,
):
    """Return a callable for GGUFConfig.create_qwen4_ple_ngram.

    The config must belong to the engine being initialized. This callback
    checks TP/eager on each invocation, checks the two shard headers and
    fingerprints, and installs the validated GGUF hash buffers on the real
    NGram owner. It supports only the first validated PLE table.
    """
    if dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise ValueError("unsupported PLE dtype")
    if (
        backend not in ("cpu", "gpu", "auto")
        or type(batch_size) is not int
        or not 1 <= batch_size <= 8192
    ):
        raise ValueError("unsupported PLE backend or batch size")
    if not callable(gather_factory):
        raise TypeError("a callable PLE gather factory is required")
    metadata = read_pair(first_path, second_path)
    cls = bind_ngram_class(
        Qwen4ExpNGramEmbedding,
        first_path,
        second_path,
        metadata,
        dtype,
        backend,
        batch_size,
        gather_factory,
        lambda: True,
        decode_graphs=decode_graphs,
    )

    def make(*args, **kwargs):
        if vllm_config.parallel_config.tensor_parallel_size != 1 or not allows(
            vllm_config.compilation_config, decode_graphs=decode_graphs
        ):
            raise ValueError(
                "Experimental GGUF PLE requires TP=1 and its selected execution mode"
            )
        return cls(*args, **kwargs)

    return make
