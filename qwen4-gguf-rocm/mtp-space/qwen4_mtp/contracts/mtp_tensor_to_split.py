"""Read a GGUF MTP projection and pass its record and bytes to the split."""

from qwen4_mtp.atoms.read_tensor_bytes import read_tensor_bytes
from qwen4_mtp.contracts.mtp_eh_to_projections import run as split


def run(path, text_config):
    layer = text_config["num_hidden_layers"]
    record, data = read_tensor_bytes(path, f"blk.{layer}.nextn.eh_proj.weight")
    left, right = split(record, data, text_config)
    return record, left, right
