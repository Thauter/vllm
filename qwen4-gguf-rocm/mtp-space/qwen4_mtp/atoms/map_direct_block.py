"""Validate direct full-attention and shared-expert MTP tensor metadata."""


def validate(record, config):
    name = record["name"].split(".", 2)[2]
    h = config["hidden_size"]
    heads, kv, dim = (
        config[k] for k in ("num_attention_heads", "num_key_value_heads", "head_dim")
    )
    shared = config["shared_expert_intermediate_size"]
    index_dim = config["indexer_head_dim"]
    shapes = {
        "attn_q.weight": ([h, 2 * heads * dim], "Q5_K"),
        "attn_k.weight": ([h, kv * dim], "Q5_K"),
        "attn_v.weight": ([h, kv * dim], "Q5_K"),
        "attn_output.weight": ([heads * dim, h], "Q5_K"),
        "attn_q_norm.weight": ([dim], "F32"),
        "attn_k_norm.weight": ([dim], "F32"),
        "indexer.q_norm.weight": ([index_dim], "F32"),
        "indexer.k_norm.weight": ([index_dim], "F32"),
        "ffn_gate_shexp.weight": ([h, shared], "Q5_K"),
        "ffn_up_shexp.weight": ([h, shared], "Q5_K"),
        "ffn_down_shexp.weight": ([shared, h], "Q5_K"),
        "ffn_gate_inp_shexp.weight": ([h], "F32"),
    }
    if name not in shapes:
        return False
    if (record["shape"], record["type"]) != shapes[name]:
        raise ValueError(f"unsupported direct MTP tensor: {record['name']}")
    return True
