"""Translate known Qwen4 config identifiers for vLLM's Qwen4 implementation."""

from copy import deepcopy


def normalize(config: dict) -> dict:
    if config.get("model_type") != "qwen4_moe":
        raise ValueError("Expected qwen4_moe model configuration")
    if config.get("architectures") != ["Qwen4MoeForConditionalGeneration"]:
        raise ValueError("Unexpected Qwen4 model architecture")
    text = config.get("text_config")
    if not isinstance(text, dict) or text.get("model_type") != "qwen4_moe_text":
        raise ValueError("Expected qwen4_moe_text configuration")
    layers = text.get("num_hidden_layers")
    if type(layers) is not int or layers < 1:
        raise ValueError("Invalid Qwen4 layer count")
    updated = deepcopy(config)
    updated["model_type"] = "qwen4_exp"
    updated["architectures"] = ["Qwen4ExpForConditionalGeneration"]
    updated["text_config"]["model_type"] = "qwen4_exp_text"
    return updated
