"""Reject invalid HC/PLE metadata and lossy norm inversion."""
import sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qwen4_text.atoms.invert_gemma_norm import invert
from qwen4_text.atoms.map_final_hc import map_final_hc
from qwen4_text.atoms.map_hc import map_hc
from qwen4_text.atoms.map_hc_norm import map_hc_norm
from qwen4_text.atoms.map_ple import map_ple
from qwen4_text.atoms.unsqueeze_ple_conv import unsqueeze
from qwen4_text.contracts.final_hc_stream_to_weights import run as final_run
from qwen4_text.contracts.ple_stream_to_weights import run as ple_run


def reject(action):
    try:
        action()
    except ValueError:
        return
    raise AssertionError("invalid input accepted")

c = {"hidden_size": 256, "hc_count": 1, "hc_lowrank": 256,
     "num_hidden_layers": 1, "ple_embed_dim": 256,
     "ple_conv_kernel_size": 4, "ple_layer_ids": [1]}
assert map_hc({"name": "blk.0.hc_attn_up.weight", "type": "Q8_0", "shape": [256, 256]}, c)
assert map_hc({"name": "blk.1.hc_attn_up.weight", "type": "Q8_0", "shape": [256, 256]}, c) is None
assert map_hc_norm({"name": "output_hc_norm.weight", "type": "F32", "shape": [256]}, c)
assert map_final_hc({"name": "output_hc_up.weight", "type": "Q5_K", "shape": [256, 256]}, c)
assert map_final_hc({"name": "output_hc_up.weight", "type": "Q4_K", "shape": [256, 256]}, c) is None
assert map_ple({"name": "blk.0.ple_conv1d.weight", "type": "F16", "shape": [4, 256]}, c)
assert map_ple({"name": "blk.1.ple_conv1d.weight", "type": "F16", "shape": [4, 256]}, c) is None
assert torch.equal(invert(torch.ones(256), 256), torch.zeros(256))
reject(lambda: invert(torch.full((256,), 1.0001), 256))
reject(lambda: invert(torch.full((256,), float("nan")), 256))
reject(lambda: unsqueeze(torch.ones((256, 4)), 256, 4))
reject(lambda: list(ple_run([("model.language_model.layers.0._gguf_ple_bogus.weight", torch.ones(1))], c)))
reject(lambda: list(final_run([("model.language_model._gguf_hc_final_down.weight_type", torch.tensor(8))], c)))
print("PASS HC/PLE metadata, lossiness, malformed stream rejection", flush=True)
