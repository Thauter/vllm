"""Use the local vLLM engine for one deterministic response."""

from pathlib import Path

from vllm import SamplingParams

from ..atoms.read_image import read as read_image
from ..atoms.read_speculative_metrics import read as read_metrics
from .config_to_engine import open_engine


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
    mmproj: Path | None = None,
    image: Path | None = None,
    mtp: bool = False,
    ple_storage: str = "disk",
    decode_graphs: bool = False,
    max_num_batched_tokens: int | None = None,
):
    if (mmproj is None) != (image is None):
        raise ValueError("Pass both a GGUF projector and an image")
    request = prompt
    if image is not None:
        request = {
            "prompt": "<|vision_start|><|image_pad|><|vision_end|>" + prompt,
            "multi_modal_data": {"image": read_image(image)},
        }
    with open_engine(
        source_config,
        first_shard,
        checkpoint_index,
        tokenizer,
        context_tokens=context_tokens,
        gpu_memory_utilization=gpu_memory_utilization,
        mmproj=mmproj,
        mtp=mtp,
        ple_storage=ple_storage,
        decode_graphs=decode_graphs,
        max_num_batched_tokens=max_num_batched_tokens,
    ) as engine:
        results = engine.generate(
            [request],
            SamplingParams(temperature=0.0, max_tokens=max_tokens),
            use_tqdm=False,
        )
        stats = read_metrics(engine.get_metrics()) if mtp else None
        return results[0].outputs[0], stats
