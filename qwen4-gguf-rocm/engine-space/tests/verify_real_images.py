"""Local integration check: same question over two different image inputs."""

import sys
from pathlib import Path

from PIL import Image
from qwen4_gguf_engine.contracts.config_to_engine import open_engine

from vllm import SamplingParams
from vllm.plugins import load_general_plugins


def main(config: Path, shard: Path, index: Path, tokenizer: Path, projector: Path):
    load_general_plugins()
    with open_engine(
        config,
        shard,
        index,
        tokenizer,
        context_tokens=256,
        gpu_memory_utilization=0.45,
        mmproj=projector,
    ) as engine:
        prompt = (
            "<|vision_start|><|image_pad|><|vision_end|>"
            "Question: What color is this image? Answer in one word:"
        )
        for name, rgb in (("red", (220, 15, 15)), ("blue", (15, 15, 220))):
            answer = (
                engine.generate(
                    [
                        {
                            "prompt": prompt,
                            "multi_modal_data": {
                                "image": Image.new("RGB", (256, 256), rgb)
                            },
                        }
                    ],
                    SamplingParams(temperature=0, max_tokens=2),
                    use_tqdm=False,
                )[0]
                .outputs[0]
                .text
            )
            print(f"{name}: {answer!r}")
            assert answer.strip().lower().startswith(name), (name, answer)


if __name__ == "__main__":
    main(*(Path(name) for name in sys.argv[1:]))
