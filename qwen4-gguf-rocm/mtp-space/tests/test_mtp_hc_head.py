"""Load and check real Q5_K MTP final mixer without full draft inference."""

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from gguf import GGMLQuantizationType
from gguf.quants import dequantize
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qwen4_mtp.atoms.validate_hc_head_stream import validate
from qwen4_mtp.contracts.gguf_to_hc_head import run
from vllm_gguf_plugin.weight_utils import gguf_quant_weights_iterator

from vllm.config import VllmConfig, set_current_vllm_config
from vllm.distributed.parallel_state import (
    destroy_distributed_environment,
    destroy_model_parallel,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm.model_executor.models.utils import AutoWeightsLoader
from vllm.models.qwen4_exp.amd.hyperconnection import (
    GatedResidual,
    HyperConnectionConfig,
)
from vllm.models.qwen4_exp.amd.mtp import _remap_mtp_weight_name


def reject(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("invalid HC stream accepted")


def main(model, config_path):
    base = "mtp.hyper_connection_mixer."
    n = base + "hc_norm.weight"
    d = base + "input_mix_weight_down.weight"
    u = base + "input_mix_weight_up.weight"
    synthetic = [
        (d.replace("weight", "weight_type"), torch.tensor(13)),
        (d, torch.zeros((256, 704), dtype=torch.uint8)),
        (u.replace("weight", "weight_type"), torch.tensor(13)),
        (u, torch.zeros((1024, 176), dtype=torch.uint8)),
        (n, torch.ones(1024)),
    ]
    validate(synthetic, 256, 4, 256)
    reject(lambda: validate(synthetic[:-1], 256, 4, 256))
    reject(lambda: validate(synthetic + synthetic[:1], 256, 4, 256))
    wrong = list(synthetic)
    wrong[0] = (wrong[0][0], torch.tensor(12))
    reject(lambda: validate(wrong, 256, 4, 256))
    with open(config_path, encoding="utf-8") as f:
        cfg = json.load(f)["text_config"]
    h, hc, rank, layer = (
        cfg["hidden_size"],
        cfg["hc_count"],
        cfg["hc_lowrank"],
        cfg["num_hidden_layers"],
    )
    values = run(model, cfg, dtype=torch.bfloat16, device="cuda")
    raw = dict(
        gguf_quant_weights_iterator(
            model,
            {
                f"blk.{layer}.nextn.hc_head_down.weight": d,
                f"blk.{layer}.nextn.hc_head_up.weight": u,
                f"blk.{layer}.nextn.hc_head_norm.weight": n,
            },
        )
    )
    mapped = dict(values)
    for name in (d, u):
        assert mapped[name].is_cuda and torch.isfinite(mapped[name]).all()
        reference = dequantize(raw[name][:2].numpy(), GGMLQuantizationType.Q5_K)
        actual = mapped[name][:2].float().cpu().numpy()
        np.testing.assert_allclose(actual, reference, rtol=0.005, atol=0.002)
    assert torch.equal(mapped[n], raw[n] - 1.0)
    conf = HyperConnectionConfig(
        hc_count=hc,
        hidden_size=h,
        params_dtype=torch.bfloat16,
        hc_lowrank=rank,
        rms_norm_eps=1e-6,
        hc_per_branch_norm=True,
    )
    with (
        set_current_vllm_config(VllmConfig()),
        tempfile.TemporaryDirectory(prefix="mtp-hc-head-") as tmp,
    ):
        try:
            init_distributed_environment(
                world_size=1,
                rank=0,
                local_rank=0,
                distributed_init_method="file://" + tmp + "/init",
                backend="gloo",
            )
            initialize_model_parallel(
                tensor_model_parallel_size=1,
                pipeline_model_parallel_size=1,
                backend="gloo",
            )
            with torch.inference_mode(), torch.device("cuda"):
                draft = nn.Module()
                draft.model = nn.Module()
                draft.model.hyper_connection_mixer = GatedResidual(
                    conf, use_combine=False, prefix="model.hyper_connection_mixer"
                )
                loaded = AutoWeightsLoader(draft).load_weights(
                    (_remap_mtp_weight_name(name), value) for name, value in values
                )
                assert loaded == {_remap_mtp_weight_name(name) for name, _ in values}
                mixer = draft.model.hyper_connection_mixer
                torch.manual_seed(42)
                x = torch.randn(2, h * hc, dtype=torch.bfloat16, device="cuda")
                for name, component in (
                    (d, mixer.input_mix_weight_down),
                    (u, mixer.input_mix_weight_up),
                ):
                    sample = x if name == d else x[:, :rank].contiguous()
                    actual = component(sample)
                    expected = sample @ mapped[name].T
                    assert torch.allclose(actual, expected, atol=0.02, rtol=0.01)
        finally:
            destroy_model_parallel()
            destroy_distributed_environment()
    print(
        "PASS: real MTP HC head weights loaded into vLLM mixer; "
        "CPU Q5_K reference and matmul match"
    )
    print("Subset only; full draft and speculative decoding remain unverified")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: test_mtp_hc_head.py FIRST_GGUF CONFIG_JSON")
    main(*sys.argv[1:])
