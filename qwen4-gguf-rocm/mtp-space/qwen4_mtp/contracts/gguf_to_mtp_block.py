"""Map a complete GGUF MTP decoder block to checkpoint-layout draft weights."""

from qwen4_backbone.contracts.stream_to_checkpoint_layout import restore
from qwen4_text.contracts.expert_stack_to_individual import run as split_experts
from qwen4_text.contracts.hc_norm_stream_to_weights import run as convert_norm
from qwen4_text.contracts.hc_stream_to_weights import run as decode_hc
from qwen4_text.contracts.indexer_parts_to_projection import run as join_indexer

from qwen4_mtp.atoms.read_mtp_metadata import read_mtp_metadata
from qwen4_mtp.atoms.validate_block_stream import validate
from qwen4_mtp.contracts.metadata_to_mtp_block_map import run as make_map


def run(path, text_config, checkpoint_names):
    from vllm_gguf_plugin.weight_utils import gguf_quant_weights_iterator

    metadata = read_mtp_metadata(path)
    mapping, cfg = make_map(metadata, text_config, checkpoint_names)
    raw = validate(
        gguf_quant_weights_iterator(path, mapping), mapping, metadata["tensors"]
    )
    weights = restore(raw, type("Config", (), cfg)())
    weights = convert_norm(weights, cfg)
    weights = decode_hc(weights, cfg)
    weights = join_indexer(weights, cfg)
    weights = split_experts(weights, cfg)
    prefix = "model.language_model.layers.0."
    result, names = [], set()
    for name, value in weights:
        if not name.startswith(prefix) or "_gguf_" in name:
            raise ValueError(f"invalid converted MTP block output: {name}")
        name = "mtp.layers.0." + name[len(prefix) :]
        if name in names:
            raise ValueError(f"duplicate converted MTP block output: {name}")
        names.add(name)
        result.append((name, value))
    return result
