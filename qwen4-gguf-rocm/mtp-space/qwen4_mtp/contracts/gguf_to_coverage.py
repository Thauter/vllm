"""Read the actual GGUF MTP inventory and report supported subsets."""

from qwen4_mtp.atoms.assess_mtp_coverage import assess
from qwen4_mtp.atoms.read_mtp_metadata import read_mtp_metadata


def run(path, text_config):
    return assess(read_mtp_metadata(path), text_config)
