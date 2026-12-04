"""Read GGUF norms and hand vLLM zero-centred GemmaRMSNorm weights."""

from qwen4_mtp.atoms.convert_norm_stream import convert
from qwen4_mtp.atoms.read_mtp_metadata import read_mtp_metadata


def run(path, text_config):
    from vllm_gguf_plugin.weight_utils import gguf_quant_weights_iterator

    metadata = read_mtp_metadata(path)
    layer = text_config.get("num_hidden_layers")
    h, hc = text_config.get("hidden_size"), text_config.get("hc_count")
    if (
        type(h) is not int
        or h <= 0
        or type(hc) is not int
        or hc <= 1
        or metadata["mtp_count"] != 1
        or metadata["first_mtp"] != layer
    ):
        raise ValueError("unsupported MTP block or dimensions")
    names = {
        f"blk.{layer}.nextn.enorm.weight": ("mtp.pre_fc_norm_embedding.weight", h),
        f"blk.{layer}.nextn.hnorm.weight": ("mtp.pre_fc_norm_hidden.weight", h * hc),
    }
    for name, (_, size) in names.items():
        found = [item for item in metadata["tensors"] if item["name"] == name]
        if len(found) != 1 or found[0]["type"] != "0" or found[0]["shape"] != [size]:
            raise ValueError(f"unsupported MTP norm metadata: {name}")
    remap = {source: target for source, (target, _) in names.items()}
    return convert(gguf_quant_weights_iterator(path, remap), h, hc)
