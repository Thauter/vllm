"""Pass record metadata and model dimensions to the router mapping atom."""
from qwen4_text.atoms.map_router_gate import map_router_gate

def run(record, config):
    return map_router_gate(record, config["hidden_size"], config["num_experts"],
                           config["num_hidden_layers"])
