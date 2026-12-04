"""Check inverse MTP projection split on synthetic and actual GGUF bytes."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qwen4_mtp.atoms.read_tensor_bytes import read_tensor_bytes
from qwen4_mtp.contracts.mtp_eh_to_projections import run as split
from qwen4_mtp.contracts.mtp_projections_to_eh import run as join
from qwen4_mtp.contracts.mtp_tensor_to_split import run as read_and_split


def main(model, config_path):
    config = {"hidden_size": 256, "num_hidden_layers": 40}
    record = {"name": "blk.40.nextn.eh_proj.weight", "shape": [512, 256], "type": "13"}
    rng = np.random.default_rng(2026)
    # Each original row has two 176-byte Q5_K blocks; compare with NumPy slices.
    original = rng.integers(0, 256, size=(256, 352), dtype=np.uint8)
    left, right = split(record, original.tobytes(), config)
    assert left == original[:, :176].tobytes()
    assert right == original[:, 176:].tobytes()
    assert join(record, left, right, config) == original.tobytes()
    for damaged, raw, conf in (
        (dict(record, type="12"), original.tobytes(), config),
        (dict(record, shape=[511, 256]), original.tobytes(), config),
        (record, original.tobytes()[:-1], config),
        (record, original.tobytes(), dict(config, hidden_size=257)),
    ):
        try:
            split(damaged, raw, conf)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid Q5_K layout accepted")
    with open(config_path, encoding="utf-8") as f:
        real_config = json.load(f)["text_config"]
    path = model
    actual_record, original_bytes = read_tensor_bytes(
        path, "blk.40.nextn.eh_proj.weight"
    )
    checked_record, embedding, hidden = read_and_split(path, real_config)
    assert checked_record == actual_record
    real = np.frombuffer(original_bytes, dtype=np.uint8).reshape(2048, 2816)
    assert embedding == real[:, :1408].tobytes()
    assert hidden == real[:, 1408:].tobytes()
    rebuilt = join(actual_record, embedding, hidden, real_config)
    assert rebuilt == original_bytes
    print("PASS synthetic inverse split and rejection tests")
    print("PASS real GGUF blk.40 Q5_K projection; packed bytes restored exactly")
    print("bytes", len(rebuilt), "sha256", hashlib.sha256(rebuilt).hexdigest())
    print("No comparison with HF source values or vLLM inference was made")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: test.py FIRST_GGUF CONFIG_JSON")
    main(*sys.argv[1:])
