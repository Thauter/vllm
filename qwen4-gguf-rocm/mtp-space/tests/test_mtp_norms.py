"""Validate MTP GGUF norm reversal and actual vLLM GemmaRMSNorm behavior."""

import json
import sys
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qwen4_mtp.atoms.convert_norm_stream import convert
from qwen4_mtp.contracts.gguf_to_mtp_norms import run
from vllm_gguf_plugin.weight_utils import gguf_quant_weights_iterator

from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.layernorm import GemmaRMSNorm
from vllm.model_executor.models.utils import AutoWeightsLoader
from vllm.models.qwen4_exp.amd.mtp import _remap_mtp_weight_name


def reject(entries):
    try:
        convert(entries, 4, 2)
    except ValueError:
        return
    raise AssertionError("invalid norm stream accepted")


def main(model, config_path):
    a = torch.tensor([0.5, 1.0, 1.5, 2.0])
    b = torch.ones(8)
    names = ["mtp.pre_fc_norm_embedding.weight", "mtp.pre_fc_norm_hidden.weight"]
    entries = list(zip(names, [a, b]))
    assert torch.equal(convert(entries, 4, 2)[0][1], a - 1)
    reject(entries[:1])
    reject(entries + entries[:1])
    reject([(names[0], a.double()), entries[1]])
    reject([(names[0], a[:-1]), entries[1]])
    reject([(names[0], a * float("nan")), entries[1]])
    reject([("unknown", a), entries[1]])
    with open(config_path, encoding="utf-8") as file:
        config = json.load(file)["text_config"]
    converted = run(model, config)
    layer = config["num_hidden_layers"]
    raw = dict(
        gguf_quant_weights_iterator(
            model,
            {
                f"blk.{layer}.nextn.enorm.weight": names[0],
                f"blk.{layer}.nextn.hnorm.weight": names[1],
            },
        )
    )
    assert set(raw) == set(names)
    for name, weight in converted:
        assert torch.equal(weight, raw[name] - 1)
    with set_current_vllm_config(VllmConfig()), torch.inference_mode():
        draft = nn.Module()
        draft.model = nn.Module()
        for name, weight in converted:
            attr = name.split(".")[1]
            setattr(draft.model, attr, GemmaRMSNorm(weight.numel(), eps=1e-6))
        loaded = AutoWeightsLoader(draft).load_weights(
            (_remap_mtp_weight_name(name), weight) for name, weight in converted
        )
        assert loaded == {_remap_mtp_weight_name(name) for name, _ in converted}
        for name, weight in converted:
            module = getattr(draft.model, name.split(".")[1])
            x = torch.linspace(-2, 2, weight.numel(), dtype=torch.float32)
            actual = module.forward_native(x)
            reference = x * torch.rsqrt(x.square().mean() + 1e-6) * raw[name]
            assert torch.allclose(actual, reference, atol=2e-6, rtol=2e-6)
    print(
        "PASS: real F32 GGUF MTP norms loaded via vLLM GemmaRMSNorm; "
        "malformed streams rejected"
    )
    print("Norm subset only; full MTP model and speculative decoding remain unverified")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: test_mtp_norms.py FIRST_GGUF CONFIG_JSON")
    main(*sys.argv[1:])
