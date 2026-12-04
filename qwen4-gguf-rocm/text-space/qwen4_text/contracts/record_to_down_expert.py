"""Pass one expert down tensor record and config to the K-quant mapping atom."""
from qwen4_text.atoms.map_down_expert import map_down_expert

def run(record, config):
    return map_down_expert(record, config)
