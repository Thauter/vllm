"""Handoff: GGUF PLE norm and convolution to vLLM layer parameters."""
import re
from qwen4_text.atoms.invert_gemma_norm import invert
from qwen4_text.atoms.unsqueeze_ple_conv import unsqueeze

_PATTERN = re.compile(r"^model\.language_model\.layers\.(\d+)\._gguf_ple_(conv1d|norm_key|norm_query|norm_conv)\.weight$")


def run(weights, config):
    seen = set()
    for name, tensor in weights:
        match = _PATTERN.fullmatch(name)
        if match is None:
            if "._gguf_ple_" in name:
                raise ValueError("unknown PLE temporary tensor")
            yield name, tensor
            continue
        layer, part = match.groups()
        if name in seen or int(layer) + 1 not in config.get("ple_layer_ids", []):
            raise ValueError("duplicate or unexpected PLE tensor")
        seen.add(name)
        hidden, hc, kernel = (config.get(k) for k in ("hidden_size", "hc_count", "ple_conv_kernel_size"))
        if any(type(x) is not int or x <= 0 for x in (hidden, hc, kernel)):
            raise ValueError("invalid PLE dimensions")
        result = unsqueeze(tensor, hidden * hc, kernel) if part == "conv1d" else invert(tensor, hidden * hc)
        yield f"model.language_model.layers.{layer}.ple.{part}.weight", result
