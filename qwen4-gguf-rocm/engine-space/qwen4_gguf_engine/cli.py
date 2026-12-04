"""Check a Qwen4 GGUF configuration or generate text on single-GPU ROCm."""

import argparse
from pathlib import Path

from qwen4_gguf_engine.contracts.config_to_engine_args import open_args
from vllm.platforms import current_platform
from vllm.plugins import load_general_plugins


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--hf-config", required=True, type=Path)
    cli.add_argument("--gguf", required=True, type=Path)
    cli.add_argument("--context-tokens", default=256, type=int)
    cli.add_argument("--max-num-batched-tokens", type=int)
    cli.add_argument("--gpu-memory-utilization", default=0.45, type=float)
    cli.add_argument("--checkpoint-index", type=Path)
    cli.add_argument("--tokenizer", type=Path)
    cli.add_argument("--prompt")
    cli.add_argument("--mmproj", type=Path)
    cli.add_argument("--image", type=Path)
    cli.add_argument("--mtp", action="store_true")
    cli.add_argument("--ple-storage", choices=("disk", "resident"), default="disk")
    cli.add_argument("--decode-graphs", action="store_true")
    cli.add_argument("--max-tokens", default=16, type=int)
    args = cli.parse_args()
    if not current_platform.is_rocm():
        raise RuntimeError("Qwen4 GGUF validation requires ROCm")

    load_general_plugins()
    if args.prompt is None and (
        args.mmproj is not None or args.image is not None or args.mtp
    ):
        cli.error("Image or MTP generation requires --prompt")
    if args.prompt is None and args.ple_storage != "disk":
        cli.error("--ple-storage=resident requires --prompt")
    if args.decode_graphs and (args.prompt is None or args.ple_storage != "resident"):
        cli.error("--decode-graphs requires --prompt and --ple-storage resident")
    if args.prompt is not None:
        if args.checkpoint_index is None or args.tokenizer is None:
            cli.error("Text generation requires --checkpoint-index and --tokenizer")
        from qwen4_gguf_engine.contracts.config_to_generation import generate

        response, stats = generate(
            args.hf_config,
            args.gguf,
            args.checkpoint_index,
            args.tokenizer,
            prompt=args.prompt,
            max_tokens=args.max_tokens,
            context_tokens=args.context_tokens,
            gpu_memory_utilization=args.gpu_memory_utilization,
            mmproj=args.mmproj,
            image=args.image,
            mtp=args.mtp,
            ple_storage=args.ple_storage,
            decode_graphs=args.decode_graphs,
            max_num_batched_tokens=args.max_num_batched_tokens,
        )
        print("Token IDs:", response.token_ids)
        print("Completion:", response.text)
        if stats is not None:
            print("MTP counters:", stats)
        return

    with open_args(
        args.hf_config,
        args.gguf,
        load_format="gguf",
        context_tokens=args.context_tokens,
        gpu_memory_utilization=args.gpu_memory_utilization,
        tokenizer=None,
        max_num_batched_tokens=args.max_num_batched_tokens,
    ) as engine_args:
        config = engine_args.create_engine_config()
        print("Architecture:", config.model_config.architectures)
        print("Quantization:", config.quant_config)
        print("Device:", config.device_config.device)
        if args.checkpoint_index is not None:
            from vllm_gguf_plugin.weight_utils import get_gguf_shard_files

            from qwen4_gguf_engine.contracts.shards_to_inventory import prepare

            names = prepare(
                tuple(get_gguf_shard_files(config.model_config.model_weights)),
                config.model_config.hf_config.get_text_config(),
                args.checkpoint_index,
            )
            print("Mapped backbone tensors:", len(names))
        print("Checked: preflight only")


if __name__ == "__main__":
    main()
