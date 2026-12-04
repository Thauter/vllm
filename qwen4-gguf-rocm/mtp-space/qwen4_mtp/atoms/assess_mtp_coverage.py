"""Classify the supported Qwen4 single-block MTP tensor inventory."""

_MTP_SUFFIXES = (
    "attn_k.weight",
    "attn_k_norm.weight",
    "attn_output.weight",
    "attn_q.weight",
    "attn_q_norm.weight",
    "attn_v.weight",
    "ffn_down_exps.weight",
    "ffn_down_shexp.weight",
    "ffn_gate_exps.weight",
    "ffn_gate_inp.weight",
    "ffn_gate_inp_shexp.weight",
    "ffn_gate_shexp.weight",
    "ffn_up_exps.weight",
    "ffn_up_shexp.weight",
    "hc_attn_down_inject.weight",
    "hc_attn_norm.weight",
    "hc_attn_up.weight",
    "hc_ffn_down_inject.weight",
    "hc_ffn_norm.weight",
    "hc_ffn_up.weight",
    "indexer.k_norm.weight",
    "indexer.k_proj.weight",
    "indexer.q_norm.weight",
    "indexer.q_proj.weight",
    "nextn.eh_proj.weight",
    "nextn.enorm.weight",
    "nextn.hnorm.weight",
    "nextn.hc_head_down.weight",
    "nextn.hc_head_norm.weight",
    "nextn.hc_head_up.weight",
)


def expected_names(layer):
    if type(layer) is not int or layer < 0:
        raise ValueError("invalid MTP block index")
    return {f"blk.{layer}." + name for name in _MTP_SUFFIXES}


def assess(metadata, config):
    layer = config.get("num_hidden_layers")
    h = config.get("hidden_size")
    hc = config.get("hc_count")
    rank = config.get("hc_lowrank")
    if (
        type(layer) is not int
        or layer < 0
        or type(h) is not int
        or h <= 0
        or type(hc) is not int
        or hc <= 1
        or type(rank) is not int
        or rank <= 0
        or config.get("mtp_num_hidden_layers") != 1
        or metadata.get("mtp_count") != 1
        or metadata.get("first_mtp") != layer
        or metadata.get("block_count") != layer + 1
    ):
        raise ValueError("unsupported MTP block configuration")
    prefix = f"blk.{layer}."
    records = metadata.get("tensors")
    if not isinstance(records, list):
        raise ValueError("invalid MTP inventory")
    by_name = {record["name"]: record for record in records}
    expected = expected_names(layer)
    if len(by_name) != len(records) or set(by_name) != expected:
        raise ValueError("MTP tensor inventory is missing, duplicate or unsupported")
    proven = {
        prefix + "nextn.eh_proj.weight": ([2 * h, h], "13"),
        prefix + "nextn.enorm.weight": ([h], "0"),
        prefix + "nextn.hnorm.weight": ([h * hc], "0"),
        prefix + "nextn.hc_head_down.weight": ([h * hc, rank], "13"),
        prefix + "nextn.hc_head_up.weight": ([rank, h * hc], "13"),
        prefix + "nextn.hc_head_norm.weight": ([h * hc], "0"),
    }
    for name, (shape, typ) in proven.items():
        if by_name[name].get("shape") != shape or by_name[name].get("type") != typ:
            raise ValueError(f"unsupported MTP projection or norm: {name}")
    return {
        "source": metadata.get("source"),
        "block": layer,
        "tensor_count": len(records),
        "subset_tensors": sorted(proven),
        "requires_block_mapping": sorted(expected - set(proven)),
        "unresolved_runtime": [
            "shared token embedding and language model head",
            "decoder numerical output and all expert placements",
            "target and draft hidden-state scheduler handoff",
            "full draft forward and speculative output validation",
        ],
        "mtp_inference_ready": False,
    }
