"""Supply normalized config and local weights to vLLM EngineArgs."""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from vllm.engine.arg_utils import EngineArgs

from ..atoms.create_engine_args import create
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
) -> Iterator[EngineArgs]:
    # Keep the original shard filename so the GGUF splitter can find its peer.
    first_shard = first_shard.absolute()
    if not first_shard.is_file():
        raise FileNotFoundError(first_shard)
    with open_config(source_config) as directory:
        yield create(
            directory,
            first_shard,
            load_format=load_format,
            context_tokens=context_tokens,
            gpu_memory_utilization=gpu_memory_utilization,
            tokenizer=tokenizer,
        )
