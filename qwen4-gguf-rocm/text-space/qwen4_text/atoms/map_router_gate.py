"""Match only a Qwen4 trunk MoE router gate with validated metadata."""
import re

def map_router_gate(record, hidden_size, experts, trunk_layers):
    name = record.get("name")
    match = re.fullmatch(r"blk\.(\d+)\.ffn_gate_inp\.weight", name or "")
    if not match:
        return None
    layer = int(match.group(1))
    if layer >= trunk_layers or record.get("shape") != [hidden_size, experts] or record.get("type") != "F32":
        return None
    return f"model.language_model.layers.{layer}.mlp.gate.weight"
