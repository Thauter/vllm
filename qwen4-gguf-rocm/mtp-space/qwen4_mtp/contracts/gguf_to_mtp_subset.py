"""Handoff: a named Qwen4 GGUF file to projection-only vLLM weight entries."""

from qwen4_mtp.atoms.read_mtp_metadata import read_mtp_metadata
from qwen4_mtp.contracts.splits_to_mtp_parameters import run as transform


def run(path, text_config):
    from vllm_gguf_plugin.weight_utils import gguf_quant_weights_iterator

    metadata = read_mtp_metadata(path)
    layer = text_config.get("num_hidden_layers")
    if metadata["mtp_count"] != 1 or metadata["first_mtp"] != layer:
        raise ValueError("Qwen4 MTP block count or position is unsupported")
    raw_name = f"blk.{layer}.nextn.eh_proj.weight"
    records = [record for record in metadata["tensors"] if record["name"] == raw_name]
    if len(records) != 1:
        raise ValueError("expected exactly one MTP projection tensor")
    iterator = gguf_quant_weights_iterator(path, {raw_name: "mtp._gguf_eh_proj.weight"})
    return transform(iterator, records[0], text_config)
