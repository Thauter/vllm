"""Require complete vLLM MTP generation and actual speculative acceptance."""

import sys
from pathlib import Path

from qwen4_gguf_engine.atoms.read_speculative_metrics import read
from qwen4_gguf_engine.contracts.config_to_engine import open_engine

from vllm import SamplingParams
from vllm.plugins import load_general_plugins


def main(config: Path, shard: Path, index: Path, tokenizer: Path) -> None:
    load_general_plugins()
    with open_engine(
        config,
        shard,
        index,
        tokenizer,
        context_tokens=256,
        gpu_memory_utilization=0.45,
        mtp=True,
    ) as engine:
        prompt = "The capital of France is"
        output = engine.generate(
            [prompt],
            SamplingParams(temperature=0.0, max_tokens=16),
            use_tqdm=False,
        )[0].outputs[0]
        counts = read(engine.get_metrics())
        print(f"Completion: {output.text}")
        print(f"Token IDs: {output.token_ids}")
        print(f"MTP counters: {counts}")
        assert output.text.strip().startswith("Paris"), output.text
        assert 0 < counts["accepted_tokens"] <= counts["draft_tokens"], counts


if __name__ == "__main__":
    main(*(Path(path) for path in sys.argv[1:]))
