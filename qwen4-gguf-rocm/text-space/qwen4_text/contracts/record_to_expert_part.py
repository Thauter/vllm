"""Pass one expert tensor record and config to the Q4_K mapping atom."""
from qwen4_text.atoms.map_expert_part import map_expert_part

def run(record, config):
    return map_expert_part(record, config)
