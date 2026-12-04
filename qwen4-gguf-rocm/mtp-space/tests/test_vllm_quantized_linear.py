"""Load real split MTP projections into vLLM GGUF linears and compare ROCm output.

Projection-only test: does not construct a complete MTP draft or server.
"""

import json
import sys
import tempfile
from pathlib import Path

import torch
from torch import nn
from vllm_gguf_plugin import ops
from vllm_gguf_plugin.quantization.config import GGUFConfig

from vllm.config import VllmConfig, set_current_vllm_config
from vllm.distributed.parallel_state import (
    destroy_distributed_environment,
    destroy_model_parallel,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm.model_executor.layers.linear import ColumnParallelLinear
from vllm.model_executor.models.utils import AutoWeightsLoader
from vllm.models.qwen4_exp.amd.mtp import _remap_mtp_weight_name
from vllm.utils.torch_utils import set_default_torch_dtype

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qwen4_mtp.contracts.gguf_to_mtp_subset import run as projections


class DraftSubset(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.model = nn.Module()
        cfg = GGUFConfig()
        for name in ("fc_embedding", "fc_hidden"):
            setattr(
                self.model,
                name,
                ColumnParallelLinear(
                    size,
                    size,
                    gather_output=True,
                    bias=False,
                    return_bias=False,
                    quant_config=cfg,
                    prefix="model." + name,
                ),
            )


def main(model, config_path):
    with open(config_path, encoding="utf-8") as source:
        config = json.load(source)["text_config"]
    assert config["hidden_size"] == 2048
    raw = projections(model, config)
    expected = {_remap_mtp_weight_name(name) for name, _ in raw}
    assert None not in expected and len(expected) == 4
    with tempfile.TemporaryDirectory(prefix="qwen4-mtp-linear-") as tmp:  # noqa: SIM117
        with (
            set_current_vllm_config(VllmConfig()),
            set_default_torch_dtype(torch.bfloat16),
            torch.inference_mode(),
        ):
            try:
                init_distributed_environment(
                    world_size=1,
                    rank=0,
                    local_rank=0,
                    distributed_init_method="file://" + tmp + "/dist-init",
                    backend="gloo",
                )
                initialize_model_parallel(
                    tensor_model_parallel_size=1,
                    pipeline_model_parallel_size=1,
                    backend="gloo",
                )
                with torch.device("cuda"):
                    draft = DraftSubset(2048).eval()
                names = AutoWeightsLoader(draft).load_weights(
                    (_remap_mtp_weight_name(name), value) for name, value in raw
                )
                assert names == expected, (names, expected)
                for name in ("fc_embedding", "fc_hidden"):
                    layer = getattr(draft.model, name)
                    layer.quant_method.process_weights_after_loading(layer)
                    assert layer.weight_type.weight_type == 13
                torch.manual_seed(1234)
                x = torch.randn((3, 2048), dtype=torch.bfloat16, device="cuda")
                for name, pos in (("fc_embedding", 1), ("fc_hidden", 3)):
                    layer = getattr(draft.model, name)
                    actual = layer(x).float()
                    raw_weight = raw[pos][1].to("cuda")
                    dense = ops.ggml_dequantize(
                        raw_weight, 13, 2048, 2048, torch.bfloat16
                    )
                    expected_output = (x @ dense.T).float()
                    assert (
                        torch.isfinite(actual).all()
                        and torch.isfinite(expected_output).all()
                    )
                    error = (actual - expected_output).square().mean().sqrt().item()
                    base = expected_output.square().mean().sqrt().item()
                    relative = error / max(base, 1e-12)
                    cosine = torch.nn.functional.cosine_similarity(
                        actual.flatten(), expected_output.flatten(), dim=0
                    ).item()
                    print(name, "relative_rms", relative, "cosine", cosine, flush=True)
                    assert relative < 0.05 and cosine > 0.99
                print(
                    "PASS: two real Q5_K MTP projections loaded through vLLM "
                    "and evaluated on ROCm"
                )
                print(
                    "Projection-only test; complete MTP draft and decoding "
                    "remain unverified"
                )
            finally:
                destroy_model_parallel()
                destroy_distributed_environment()


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: test.py FIRST_GGUF CONFIG_JSON")
    main(*sys.argv[1:])
