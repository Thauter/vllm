"""Validate installed text and image generation with Qwen4 MTP enabled."""

import argparse
from pathlib import Path

from PIL import Image
from qwen4_gguf_engine.atoms.read_speculative_metrics import read
from qwen4_gguf_engine.contracts.config_to_engine import open_engine
from qwen4_ple.vllm_adapter import Qwen4PLEGather

from vllm import SamplingParams
from vllm.plugins import load_general_plugins


def main(
    config: Path,
    shard: Path,
    index: Path,
    tokenizer: Path,
    projector: Path,
    *,
    ple_storage: str = "disk",
) -> None:
    load_general_plugins()
    with open_engine(
        config,
        shard,
        index,
        tokenizer,
        context_tokens=256,
        gpu_memory_utilization=0.45,
        mmproj=projector,
        mtp=True,
        ple_storage=ple_storage,
    ) as engine:
        if ple_storage == "resident":
            (packed_bytes,) = engine.apply_model(
                lambda model: [
                    module._packed_table.numel()
                    for module in model.modules()
                    if isinstance(module, Qwen4PLEGather)
                    and module._packed_table is not None
                ]
            )
            assert len(packed_bytes) == 1 and packed_bytes[0] > 0, packed_bytes
            print(f"Resident packed PLE bytes: {packed_bytes[0]}")
        text = engine.generate(
            ["The capital of France is"],
            SamplingParams(temperature=0, max_tokens=16),
            use_tqdm=False,
        )[0].outputs[0]
        stats = read(engine.get_metrics())
        assert text.text.strip().startswith("Paris"), text
        assert 0 < stats["accepted_tokens"] <= stats["draft_tokens"], stats
        print(f"Text: {text.text!r}, tokens={text.token_ids}, MTP={stats}")
        prompt = (
            "<|vision_start|><|image_pad|><|vision_end|>"
            "Question: What color is this image? Answer in one word:"
        )
        for name, rgb in (("red", (220, 15, 15)), ("blue", (15, 15, 220))):
            request = {
                "prompt": prompt,
                "multi_modal_data": {"image": Image.new("RGB", (256, 256), rgb)},
            }
            answer = (
                engine.generate(
                    [request],
                    SamplingParams(temperature=0, max_tokens=8),
                    use_tqdm=False,
                )[0]
                .outputs[0]
                .text
            )
            updated = read(engine.get_metrics())
            diff = {key: updated[key] - stats[key] for key in updated}
            print(f"{name}: {answer!r}, MTP={diff}")
            assert answer.strip().lower().startswith(name), (name, answer)
            assert diff["draft_tokens"] > 0, diff
            assert 0 <= diff["accepted_tokens"] <= diff["draft_tokens"], diff
            stats = updated


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "shard", "index", "tokenizer", "projector"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--ple-storage", choices=("disk", "resident"), default="disk")
    main(**vars(parser.parse_args()))
