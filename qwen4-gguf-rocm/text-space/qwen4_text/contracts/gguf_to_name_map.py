"""Pass actual shard metadata to the fail-closed Qwen4 mapping contract."""
from qwen4_text.atoms.read_gguf_records import read_gguf_records
from qwen4_text.contracts.records_to_name_map import run as map_records

def run(paths, config, checkpoint_names):
    return map_records(read_gguf_records(paths), config, checkpoint_names)
