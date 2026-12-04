"""Recognize PLE projections, convolution and Gemma norms for configured layers."""
import re


def map_ple(record, config):
    match = re.fullmatch(r"blk\.(\d+)\.ple_(key|value|conv1d|norm_key|norm_query|norm_conv)\.weight", record.get("name") or "")
    if not match:
        return None
    layer, part = match.groups()
    layer = int(layer)
    hidden, hc, embed, kernel = (config.get(k) for k in
                                  ("hidden_size", "hc_count", "ple_embed_dim", "ple_conv_kernel_size"))
    layers = config.get("ple_layer_ids")
    if (any(type(x) is not int or x <= 0 for x in (hidden, hc, embed, kernel))
        or not isinstance(layers, list) or layer + 1 not in layers):
        return None
    shapes = {"key": ([embed, hidden * hc], "BF16"),
              "value": ([embed, hidden], "BF16"),
              "conv1d": ([kernel, hidden * hc], "F16"),
              "norm_key": ([hidden * hc], "F32"),
              "norm_query": ([hidden * hc], "F32"),
              "norm_conv": ([hidden * hc], "F32")}
    if (record.get("shape"), record.get("type")) != shapes[part]:
        return None
    prefix = f"model.language_model.layers.{layer}.ple."
    target = prefix + {"key": "key_proj.weight", "value": "value_proj.weight",
                       "conv1d": "conv1d.weight", "norm_key": "norm_key.weight",
                       "norm_query": "norm_query.weight", "norm_conv": "norm_conv.weight"}[part]
    if part in ("key", "value"):
        return target, target
    return f"model.language_model.layers.{layer}._gguf_ple_{part}.weight", target
