"""Test projection-only plugin iterator handoff with synthetic and real GGUF."""

import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qwen4_mtp.contracts.gguf_to_mtp_subset import run as real_subset
from qwen4_mtp.contracts.splits_to_mtp_parameters import run as transform
from vllm_gguf_plugin.weight_utils import gguf_quant_weights_iterator

from vllm.models.qwen4_exp.amd.mtp import _remap_mtp_weight_name

TYPE = "mtp._gguf_eh_proj.weight_type"
WEIGHT = "mtp._gguf_eh_proj.weight"
NAMES = [
    "mtp.fc_embedding.weight_type",
    "mtp.fc_embedding.weight",
    "mtp.fc_hidden.weight_type",
    "mtp.fc_hidden.weight",
]


def expect_error(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("unsafe MTP stream was accepted")


def main(model, config_path):
    config = {"hidden_size": 256, "num_hidden_layers": 40}
    record = {"name": "blk.40.nextn.eh_proj.weight", "shape": [512, 256], "type": "13"}
    weight = (
        torch.arange(256 * 352, dtype=torch.int64)
        .remainder(256)
        .to(torch.uint8)
        .reshape(256, 352)
    )
    qtype = torch.tensor(13)
    result = transform([(TYPE, qtype), (WEIGHT, weight)], record, config)
    assert [name for name, _ in result] == NAMES
    assert all(
        _remap_mtp_weight_name(name) == name.replace("mtp.", "model.", 1)
        for name in NAMES
    )
    assert torch.equal(result[1][1], weight[:, :176])
    assert torch.equal(result[3][1], weight[:, 176:])
    assert torch.equal(torch.cat((result[1][1], result[3][1]), dim=1), weight)
    assert result[1][1].is_contiguous() and result[3][1].is_contiguous()
    expect_error(lambda: transform([(TYPE, qtype)], record, config))
    expect_error(
        lambda: transform(
            [(TYPE, qtype), (TYPE, qtype), (WEIGHT, weight)], record, config
        )
    )
    expect_error(
        lambda: transform([(TYPE, torch.tensor(12)), (WEIGHT, weight)], record, config)
    )
    expect_error(
        lambda: transform([(TYPE, qtype), (WEIGHT, weight.float())], record, config)
    )
    expect_error(
        lambda: transform([(TYPE, qtype), (WEIGHT, weight[:, :-1])], record, config)
    )
    expect_error(
        lambda: transform(
            [(TYPE, qtype), (WEIGHT, weight), ("other", qtype)], record, config
        )
    )
    expect_error(
        lambda: transform(
            [(TYPE, qtype), (WEIGHT, weight)],
            dict(record, name="blk.39.nextn.eh_proj.weight"),
            config,
        )
    )

    with open(config_path, encoding="utf-8") as source:
        real_config = json.load(source)["text_config"]
    result = real_subset(model, real_config)
    assert [name for name, _ in result] == NAMES
    raw_name = "blk.40.nextn.eh_proj.weight"
    raw_entries = list(gguf_quant_weights_iterator(model, {raw_name: WEIGHT}))
    raw = dict(raw_entries)[WEIGHT]
    assert tuple(raw.shape) == (2048, 2816)
    assert result[0][1].item() == 13 and result[2][1].item() == 13
    assert torch.equal(result[1][1], raw[:, :1408])
    assert torch.equal(result[3][1], raw[:, 1408:])
    assert torch.equal(torch.cat((result[1][1], result[3][1]), 1), raw)
    print(
        "PASS: synthetic stream errors, actual AMD name remap, "
        "real Q5_K iterator and projection split"
    )
    print("Projection-only subset; no full Qwen4 MTP model or HF weight comparison.")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: test.py FIRST_GGUF CONFIG_JSON")
    main(*sys.argv[1:])
