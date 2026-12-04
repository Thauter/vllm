"""Build vLLM arguments for a single GPU, eager Qwen4 text engine."""

from pathlib import Path

from vllm.engine.arg_utils import EngineArgs


def create(
    config_dir: Path,
    weights: Path,
    *,
    load_format: str,
    context_tokens: int,
    gpu_memory_utilization: float,
    tokenizer: Path | None,
    max_num_seqs: int = 1,
    max_num_batched_tokens: int | None = None,
) -> EngineArgs:
    if type(max_num_seqs) is not int or max_num_seqs < 1:
        raise ValueError("max_num_seqs must be a positive integer")
    if max_num_batched_tokens is not None and (
        type(max_num_batched_tokens) is not int or max_num_batched_tokens < max_num_seqs
    ):
        raise ValueError(
            "max_num_batched_tokens must cover at least one token per sequence"
        )
    batch_tokens = (
        context_tokens if max_num_batched_tokens is None else max_num_batched_tokens
    )
    return EngineArgs(
        model=str(config_dir),
        model_weights=str(weights),
        tokenizer=str(tokenizer) if tokenizer is not None else None,
        tokenizer_mode="hf",
        skip_tokenizer_init=tokenizer is None,
        served_model_name=["qwen4-35b-a3b-gguf"],
        config_format="hf",
        load_format=load_format,
        quantization="gguf",
        dtype="bfloat16",
        language_model_only=True,
        max_model_len=context_tokens,
        max_num_batched_tokens=batch_tokens,
        max_num_seqs=max_num_seqs,
        enforce_eager=True,
        enable_prefix_caching=False,
        gpu_memory_utilization=gpu_memory_utilization,
        seed=0,
    )
