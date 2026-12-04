"""Open the local vLLM engine with checked model assets."""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from vllm import LLM, envs

from ..loader import LOAD_FORMAT, register
from .args_to_decode_graphs import enable as enable_decode_graphs
from .config_to_engine_args import open_args
from .config_to_speculative import configure


@contextmanager
def open_engine(
    source_config: Path,
    first_shard: Path,
    checkpoint_index: Path,
    tokenizer: Path,
    *,
    context_tokens: int,
    gpu_memory_utilization: float,
    mmproj: Path | None = None,
    mtp: bool = False,
    ple_storage: str = "disk",
    max_num_seqs: int = 1,
    max_num_batched_tokens: int | None = None,
    decode_graphs: bool = False,
) -> Iterator[LLM]:
    if envs.VLLM_ENABLE_V1_MULTIPROCESSING:
        raise ValueError("Use VLLM_ENABLE_V1_MULTIPROCESSING=0 for this local runner")
    register()
    with open_args(
        source_config,
        first_shard,
        load_format=LOAD_FORMAT,
        context_tokens=context_tokens,
        gpu_memory_utilization=gpu_memory_utilization,
        tokenizer=tokenizer,
        image_mode=mmproj is not None,
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=max_num_batched_tokens,
    ) as args:
        args.model_loader_extra_config = {
            "checkpoint_index": str(checkpoint_index.absolute()),
            "ple_storage": ple_storage,
        }
        if mmproj is not None:
            args.model_loader_extra_config["mmproj"] = str(mmproj.absolute())
        if mtp:
            configure(args, checkpoint_index)
        if decode_graphs:
            enable_decode_graphs(args)
        yield LLM.from_engine_args(args)
