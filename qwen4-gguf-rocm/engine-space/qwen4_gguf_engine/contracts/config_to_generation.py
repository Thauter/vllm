"""Load Qwen4 through the vLLM engine and generate one deterministic response."""

from pathlib import Path

from vllm import LLM, SamplingParams, envs

from ..loader import LOAD_FORMAT, register
from .config_to_engine_args import open_args


def generate(
    source_config: Path,
    first_shard: Path,
    checkpoint_index: Path,
    tokenizer: Path,
    *,
    prompt: str,
    max_tokens: int,
    context_tokens: int,
    gpu_memory_utilization: float,
):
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
    ) as args:
        args.model_loader_extra_config = {
            "checkpoint_index": str(checkpoint_index.absolute())
        }
        engine = LLM.from_engine_args(args)
        results = engine.generate(
            [prompt],
            SamplingParams(temperature=0.0, max_tokens=max_tokens),
            use_tqdm=False,
        )
        return results[0].outputs[0]
