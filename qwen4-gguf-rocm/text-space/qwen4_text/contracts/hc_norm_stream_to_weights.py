"""Handoff: GGUF HC effective norm scales to BF16 zero-centered weights."""
import re
from qwen4_text.atoms.invert_gemma_norm import invert

_PATTERN = re.compile(r"^model\.language_model\.layers\.(\d+)\._gguf_hc_(attn|ffn)_norm\.weight$")
_FINAL = "model.language_model._gguf_hc_final_norm.weight"


def run(weights, config):
    seen = set()
    for name, tensor in weights:
        match = _PATTERN.fullmatch(name)
        if not match and name != _FINAL:
            yield name, tensor
            continue
        hidden, hc, layers = (config.get(k) for k in ("hidden_size", "hc_count", "num_hidden_layers"))
        if any(type(x) is not int or x <= 0 for x in (hidden, hc, layers)) or name in seen:
            raise ValueError("invalid or duplicate HC norm")
        seen.add(name)
        if name == _FINAL:
            target = "model.language_model.hyper_connection_mixer.hc_norm.weight"
        else:
            layer, branch = match.groups()
            if int(layer) >= layers:
                raise ValueError("HC norm layer outside trunk")
            branch_name = "attn" if branch == "attn" else "mlp"
            target = f"model.language_model.layers.{layer}.{branch_name}_hyper_connection.hc_norm.weight"
        yield target, invert(tensor, hidden * hc)
