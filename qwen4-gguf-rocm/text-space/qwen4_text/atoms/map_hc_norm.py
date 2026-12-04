"""Recognize a trunk or final HC effective-scale norm."""
import re


def map_hc_norm(record, config):
    name = record.get("name") or ""
    match = re.fullmatch(r"blk\.(\d+)\.hc_(attn|ffn)_norm\.weight", name)
    final = name == "output_hc_norm.weight"
    hidden, hc, layers = (config.get(k) for k in ("hidden_size", "hc_count", "num_hidden_layers"))
    if (not match and not final) or any(type(x) is not int or x <= 0 for x in (hidden, hc, layers)):
        return None
    if record.get("type") != "F32" or record.get("shape") != [hidden * hc]:
        return None
    if final:
        return ("model.language_model._gguf_hc_final_norm.weight",
                "model.language_model.hyper_connection_mixer.hc_norm.weight")
    layer, branch = match.groups()
    if int(layer) >= layers:
        return None
    branch_name = "attn" if branch == "attn" else "mlp"
    return (f"model.language_model.layers.{layer}._gguf_hc_{branch}_norm.weight",
            f"model.language_model.layers.{layer}.{branch_name}_hyper_connection.hc_norm.weight")
