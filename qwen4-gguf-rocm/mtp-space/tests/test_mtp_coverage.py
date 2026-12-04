"""Check real MTP inventory and reject incomplete or invalid metadata."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qwen4_mtp.atoms.assess_mtp_coverage import assess
from qwen4_mtp.atoms.read_mtp_metadata import read_mtp_metadata


def fails(fn, exception):
    try:
        fn()
    except exception:
        return
    raise AssertionError(f"expected {exception.__name__}")


def main(model, config_path):
    with open(config_path, encoding="utf-8") as file:
        config = json.load(file)["text_config"]
    metadata = read_mtp_metadata(model)
    report = assess(metadata, config)
    assert report["tensor_count"] == 30
    assert len(report["subset_tensors"]) == 6
    assert len(report["requires_block_mapping"]) == 24
    assert report["mtp_inference_ready"] is False
    records = metadata["tensors"]
    fails(lambda: assess(dict(metadata, tensors=records[:-1]), config), ValueError)
    fails(
        lambda: assess(dict(metadata, tensors=records + records[:1]), config),
        ValueError,
    )
    fails(
        lambda: assess(
            dict(metadata, tensors=records + [dict(records[0], name="unknown")]), config
        ),
        ValueError,
    )
    fails(lambda: assess(metadata, dict(config, mtp_num_hidden_layers=2)), ValueError)
    changed = [
        dict(item, type="12") if item["name"].endswith("nextn.eh_proj.weight") else item
        for item in records
    ]
    fails(lambda: assess(dict(metadata, tensors=changed), config), ValueError)
    print("PASS: real MTP inventory: 6 head tensors and 24 block tensors")
    print("PASS: missing, duplicate, unknown, invalid count and wrong type rejected")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: test_mtp_coverage.py FIRST_GGUF CONFIG_JSON")
    main(*sys.argv[1:])
