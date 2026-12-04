"""Supply normalized config and local weights to vLLM EngineArgs."""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from vllm.engine.arg_utils import EngineArgs

from ..atoms.create_engine_args import create
from ..atoms.stage_vision_processor import stage
from .normalized_config_to_scratch import open_config


@contextmanager
def open_args(
    source_config: Path,
    first_shard: Path,
    *,
    load_format: str,
    context_tokens: int,
    gpu_memory_utilization: float,
    tokenizer: Path | None,
    image_mode: bool = False,
    max_num_seqs: int = 1,
    max_num_batched_tokens: int | None = None,
) -> Iterator[EngineArgs]:
    # Keep the original shard filename so the GGUF splitter can find its peer.
    first_shard = first_shard.absolute()
    if not first_shard.is_file():
        raise FileNotFoundError(first_shard)
    with open_config(source_config) as directory:
        if image_mode:
            if tokenizer is None:
                raise ValueError("Vision inference requires local processor files")
            stage(tokenizer, directory)
            tokenizer = directory
        args = create(
            directory,
            first_shard,
            load_format=load_format,
            context_tokens=context_tokens,
            gpu_memory_utilization=gpu_memory_utilization,
            tokenizer=tokenizer,
            max_num_seqs=max_num_seqs,
            max_num_batched_tokens=max_num_batched_tokens,
        )
        if image_mode:
            args.language_model_only = False
            args.limit_mm_per_prompt = {"image": 1, "video": 0}
            args.mm_processor_kwargs = {
                "size": {"shortest_edge": 32 * 32, "longest_edge": 256 * 256}
            }
        yield args
