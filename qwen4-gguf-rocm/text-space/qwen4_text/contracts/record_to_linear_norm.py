"""Pass record metadata and model dimensions to the linear norm mapping atom."""
from qwen4_text.atoms.map_linear_norm import map_linear_norm

def run(record, config):
    return map_linear_norm(record, config["linear_value_head_dim"], config["layer_types"])
