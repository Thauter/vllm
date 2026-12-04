"""Pass a single indexer tensor record and config to the mapping atom."""
from qwen4_text.atoms.map_indexer_part import map_indexer_part

def run(record, config):
    return map_indexer_part(record, config)
