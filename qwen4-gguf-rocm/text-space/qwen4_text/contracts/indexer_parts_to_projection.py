"""Buffer matching Q/K parts and pass each complete pair to the join atom."""
import re
from qwen4_text.atoms.join_indexer_tensors import join_indexer_tensors

_PATTERN = re.compile(
    r"^(model\.language_model\.layers\.(\d+)\.self_attn\.indexer\.)"
    r"_gguf_([qk])_part\.weight$"
)

def run(weights, config):
    pending, completed = {}, set()
    layers = config["layer_types"]
    for name, tensor in weights:
        match = _PATTERN.fullmatch(name)
        if match is None:
            if "_gguf_" in name:
                raise ValueError("unknown GGUF temporary tensor name")
            yield name, tensor
            continue
        prefix, layer_text, part = match.groups()
        layer = int(layer_text)
        if layer >= len(layers) or layers[layer] != "full_attention":
            raise ValueError("indexer projection belongs to an unsupported layer")
        if layer in completed:
            raise ValueError("duplicate completed indexer projection")
        pair = pending.setdefault(layer, {})
        if part in pair:
            raise ValueError("duplicate indexer projection part")
        pair[part] = tensor
        if len(pair) == 2:
            width, dim = config["hidden_size"], config["indexer_head_dim"]
            q_shape = (config["indexer_n_heads"] * dim, width)
            k_shape = (config["indexer_kv_heads"] * dim, width)
            joined = join_indexer_tensors(pair["q"], pair["k"], q_shape, k_shape)
            del pending[layer]
            completed.add(layer)
            yield prefix + "index_qk_proj.weight", joined
    if pending:
        raise ValueError(f"incomplete indexer projection parts in layers {sorted(pending)}")
