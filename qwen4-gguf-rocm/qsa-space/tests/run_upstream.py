"""Run relevant existing upstream QSA tests under the fork-source overlay."""

from pathlib import Path

import pytest

repo = Path(__file__).resolve().parents[3]
result = pytest.main(
    [
        str(repo / "tests/models/qwen4_exp/test_qsa_amd.py"),
        "-q",
        "--noconftest",
        "-k",
        "test_qsa_sparse_paged_attention_matches_reference and "
        "(tp1_split64 or tp4_split8)",
    ]
)
raise SystemExit(result)
