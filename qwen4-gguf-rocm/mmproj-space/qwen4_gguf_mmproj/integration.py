"""Guarded entry points for composing Qwen4 text and vision weight streams.

Prepare the plan and add its unquantized_modules to the GGUF quantization
configuration before model construction. Streams are lazy and non-atomic.
"""

from qwen4_gguf_mmproj.contracts.plan_to_vision_stream import stream as vision_stream
from qwen4_gguf_mmproj.contracts.text_to_combined_stream import compose
from qwen4_gguf_mmproj.contracts.vision_mapping_to_plan import prepare


def prepare_vision(mmproj_path: str, config_path: str) -> dict:
    return prepare(mmproj_path, config_path)


def vision_weights(plan: dict):
    return vision_stream(plan)


def combined_weights(text_weights, plan: dict):
    return compose(text_weights, plan)
