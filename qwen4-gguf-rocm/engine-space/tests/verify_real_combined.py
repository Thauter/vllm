"""Validate installed text and image generation with Qwen4 MTP enabled."""

import sys
from pathlib import Path

from PIL import Image
from qwen4_gguf_engine.atoms.read_speculative_metrics import read
from qwen4_gguf_engine.contracts.config_to_engine import open_engine

from vllm import SamplingParams
from vllm.plugins import load_general_plugins


def main(
    config: Path, shard: Path, index: Path, tokenizer: Path, projector: Path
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
    ) as engine:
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
    main(*(Path(name) for name in sys.argv[1:]))
