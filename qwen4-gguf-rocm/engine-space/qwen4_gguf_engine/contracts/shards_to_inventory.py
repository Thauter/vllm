"""Plan complete coverage of the local Qwen4 text weights."""

from pathlib import Path

from qwen4_backbone.contracts.tensor_to_name import map_weight
from qwen4_mtp.atoms.assess_mtp_coverage import assess, expected_names
from qwen4_mtp.atoms.read_mtp_metadata import read_mtp_metadata
from qwen4_text.atoms.read_gguf_records import read_gguf_records
from qwen4_text.contracts.qwen4_adapter import _dimensions
from qwen4_text.contracts.records_to_name_map import run as map_remaining

from ..atoms.read_checkpoint_names import read as read_checkpoint


def prepare(paths: tuple[str, ...], config, checkpoint_index: Path) -> dict[str, str]:
    if len(paths) != 2 or not all(Path(path).is_file() for path in paths):
        raise ValueError("Expected exactly two local Qwen4 GGUF backbone shards")
    checkpoint_names = read_checkpoint(checkpoint_index)
    mtp = read_mtp_metadata(paths[0])
    assess(mtp, vars(config))
    excluded = expected_names(mtp["first_mtp"]) | {"per_layer_token_embd.weight"}
    records = read_gguf_records(paths)
    actual = {record["name"] for record in records}
    if len(actual) != len(records) or not excluded <= actual:
        raise ValueError("Missing expected MTP/PLE tensor or duplicate GGUF name")
    remaining = []
    mapped = {}
    for record in records:
        name = record["name"]
        if name in excluded:
            continue
        if target := map_weight(name, config.layer_types):
            mapped[name] = target
        else:
            remaining.append(record)
    mapped.update(map_remaining(remaining, _dimensions(config), checkpoint_names))
    if len(set(mapped.values())) != len(mapped):
        raise ValueError("Duplicate Qwen4 GGUF destination name")
    if set(mapped) | excluded != actual:
        raise ValueError("Incomplete Qwen4 GGUF inventory")
    return mapped
