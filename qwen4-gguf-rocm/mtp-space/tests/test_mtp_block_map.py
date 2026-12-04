# ruff: noqa: E402
"""Validate 24 actual MTP decoder tensor records against the HF index."""

import json
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[2]
for space in ("mtp-space", "backbone-space", "text-space"):
    sys.path.insert(0, str(root / space))
from qwen4_mtp.atoms.read_mtp_metadata import read_mtp_metadata
from qwen4_mtp.contracts.metadata_to_mtp_block_map import run


def main(model, config, index):
    metadata = read_mtp_metadata(model)
    with open(config, encoding="utf-8") as f:
        cfg = json.load(f)["text_config"]
    with open(index, encoding="utf-8") as f:
        names = set(json.load(f)["weight_map"])
    mapping, _ = run(metadata, cfg, names)
    assert len(mapping) == 24
    for missing in (set(), names - {"mtp.layers.0.self_attn.q_proj.weight"}):
        try:
            run(metadata, cfg, missing)
        except ValueError:
            pass
        else:
            raise AssertionError("missing HF checkpoint identity accepted")
    print(
        "PASS: 24 real MTP block records match converter mappings and "
        "pinned HF checkpoint names"
    )


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit("usage: test_mtp_block_map.py GGUF CONFIG CHECKPOINT_INDEX")
    main(*sys.argv[1:])
