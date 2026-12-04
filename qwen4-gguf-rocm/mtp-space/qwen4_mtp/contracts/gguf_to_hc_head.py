"""Read and convert the MTP final HC mixer for unquantized vLLM layers."""

from qwen4_mtp.atoms.dequant_hc_head import dequantize
from qwen4_mtp.atoms.read_mtp_metadata import read_mtp_metadata
from qwen4_mtp.atoms.validate_hc_head_stream import validate


def run(path, text_config, *, dtype, device):
    from vllm_gguf_plugin.weight_utils import gguf_quant_weights_iterator

    metadata = read_mtp_metadata(path)
    layer = text_config.get("num_hidden_layers")
    h, hc, rank = (
        text_config.get("hidden_size"),
        text_config.get("hc_count"),
        text_config.get("hc_lowrank"),
    )
    if (
        any(type(x) is not int or x <= 0 for x in (h, hc, rank))
        or hc <= 1
        or h * hc % 256
        or rank % 256
        or metadata["mtp_count"] != 1
        or metadata["first_mtp"] != layer
    ):
        raise ValueError("unsupported MTP head configuration")
    base = "mtp.hyper_connection_mixer."
    specs = {
        f"blk.{layer}.nextn.hc_head_down.weight": (
            base + "input_mix_weight_down.weight",
            [h * hc, rank],
            "13",
        ),
        f"blk.{layer}.nextn.hc_head_up.weight": (
            base + "input_mix_weight_up.weight",
            [rank, h * hc],
            "13",
        ),
        f"blk.{layer}.nextn.hc_head_norm.weight": (
            base + "hc_norm.weight",
            [h * hc],
            "0",
        ),
    }
    for name, (_, shape, typ) in specs.items():
        records = [item for item in metadata["tensors"] if item["name"] == name]
        if (
            len(records) != 1
            or records[0]["type"] != typ
            or records[0]["shape"] != shape
        ):
            raise ValueError(f"unsupported MTP HC metadata: {name}")
    values = validate(
        gguf_quant_weights_iterator(
            path, {name: value[0] for name, value in specs.items()}
        ),
        h,
        hc,
        rank,
    )
    down = base + "input_mix_weight_down.weight"
    up = base + "input_mix_weight_up.weight"
    norm = base + "hc_norm.weight"
    return [
        (down, dequantize(values[down], rank, h * hc, dtype, device)),
        (up, dequantize(values[up], h * hc, rank, dtype, device)),
        (norm, values[norm] - 1.0),
    ]
