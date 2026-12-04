"""Select the checked same-GGUF draft loader for opt-in MTP."""

from pathlib import Path

from vllm import envs
from vllm.engine.arg_utils import EngineArgs


def configure(args: EngineArgs, index: Path) -> None:
    from qwen4_mtp.loader import LOAD_FORMAT, register

    if envs.VLLM_USE_V2_MODEL_RUNNER is not True:
        raise ValueError("Set VLLM_USE_V2_MODEL_RUNNER=1 to use Qwen4 GGUF MTP")
    register()
    args.disable_log_stats = False
    args.speculative_config = {
        "method": "mtp",
        "num_speculative_tokens": 1,
        "draft_load_config": {
            "load_format": LOAD_FORMAT,
            "model_loader_extra_config": {"checkpoint_index": str(index.absolute())},
        },
    }
