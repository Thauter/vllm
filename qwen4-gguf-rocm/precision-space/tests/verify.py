"""Check the opt-in handoff against synthetic and real Q5_K GGUF values."""
import sys
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace

import gguf
import numpy as np
import torch
from gguf.quants import dequantize

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from atoms.resolve_q5_backend import resolve_q5_backend
from atoms.invoke_q5_backend import invoke_backend
from contracts.backend_to_result import decode_q5_k


def rejected(action, exception):
    try:
        action()
    except exception:
        return
    raise AssertionError("invalid input was accepted")


def verify(packed):
    rows, width = packed.shape[0], packed.shape[1] // 176 * 256
    expected = dequantize(packed, gguf.GGMLQuantizationType.Q5_K)
    device_data = torch.from_numpy(packed.copy()).to("cuda")
    actual = decode_q5_k(device_data, "Q5_K", rows, width).cpu()
    np.testing.assert_array_equal(actual.numpy(), expected)
    assert torch.equal(actual.bfloat16(), torch.from_numpy(expected).bfloat16())
    rejected(lambda: decode_q5_k(device_data, "Q4_K", rows, width), ValueError)
    rejected(lambda: decode_q5_k(device_data, "Q5_K", rows, width + 1), ValueError)
    rejected(lambda: decode_q5_k(device_data, "Q5_K", rows + 1, width), ValueError)
    rejected(lambda: decode_q5_k(device_data.float(), "Q5_K", rows, width), ValueError)


def main():
    rejected(lambda: decode_q5_k(torch.zeros((1, 176), dtype=torch.uint8),
                                 "Q5_K", 1, 256), ValueError)
    with patch("importlib.metadata.version", return_value="0.0.6"):
        rejected(resolve_q5_backend, RuntimeError)
    with patch("importlib.import_module", side_effect=ImportError("unavailable")):
        rejected(resolve_q5_backend, RuntimeError)
    with patch("importlib.import_module", return_value=SimpleNamespace(
        ggml_dequantize_q5_k_triton=lambda wrong: wrong
    )):
        rejected(resolve_q5_backend, RuntimeError)
    rejected(lambda: invoke_backend(lambda *args: torch.zeros(1),
                                    torch.zeros(1), 1, 256), RuntimeError)
    rng = np.random.default_rng(39)
    synthetic = rng.integers(0, 256, (16, 176), dtype=np.uint8)
    synthetic[:, :4] = np.array([0x1f, 0x21, 0xd2, 0x1c], dtype=np.uint8)
    verify(synthetic)
    print("PASS synthetic Q5_K and rejection paths", flush=True)
    path = ("/home/thauter/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/"
            "snapshots/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q4_K_XL/"
            "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf")
    tensor = next(t for t in gguf.GGUFReader(path).tensors
                  if t.name == "blk.40.hc_attn_down_inject.weight")
    assert tensor.tensor_type.name == "Q5_K"
    verify(np.array(tensor.data, dtype=np.uint8, copy=True))
    print("PASS real HC Q5_K 260x8192 exact FP32 and BF16 vs GGUF CPU", flush=True)
    print("No vLLM model loading or inference tested", flush=True)


if __name__ == "__main__":
    main()
