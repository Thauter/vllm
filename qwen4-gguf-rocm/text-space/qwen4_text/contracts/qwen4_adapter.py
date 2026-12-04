"""Experimental Qwen4 plugin adapter; never certifies a real model."""
from vllm_gguf_plugin.weights_adapter.base import BaseGGUFWeightsAdapter
from qwen4_text.contracts.hc_stream_to_weights import run as decode_hc
from qwen4_text.contracts.hc_norm_stream_to_weights import run as convert_hc_norm
from qwen4_text.contracts.final_hc_stream_to_weights import run as decode_final_hc
from qwen4_text.contracts.ple_stream_to_weights import run as convert_ple
from qwen4_text.contracts.gguf_to_name_map import run as map_shards
from qwen4_text.contracts.indexer_parts_to_projection import run as join_indexer_parts
from qwen4_text.contracts.expert_stack_to_individual import run as split_experts

def _dimensions(config):
    return {name: getattr(config, name, None) for name in
            ("hidden_size", "num_experts", "num_hidden_layers", "linear_value_head_dim",
             "layer_types", "indexer_n_heads", "indexer_kv_heads", "indexer_head_dim",
             "moe_intermediate_size", "hc_count", "hc_lowrank", "ple_layer_ids",
             "ple_embed_dim", "ple_conv_kernel_size")}

class Qwen4GGUFPrototype(BaseGGUFWeightsAdapter):
    # Set only by the process-local registration context.
    checkpoint_names = None
    fixture_only = False

    @classmethod
    def matches(cls, config):
        return getattr(config, "model_type", None) == "qwen4_exp"

    @classmethod
    def architecture(cls, config):
        return "Qwen4ExpForConditionalGeneration" if cls.matches(config) else None

    def build_name_map(self, files, model_config):
        if files.mm_proj is not None:
            raise ValueError("Qwen4 prototype does not support vision projector weights")
        if self.checkpoint_names is None:
            raise ValueError("an explicit pinned checkpoint-name set is required")
        config = model_config.hf_config.get_text_config()
        result = map_shards(files.backbone, _dimensions(config), self.checkpoint_names)
        if not self.fixture_only:
            raise ValueError("Qwen4 prototype cannot certify a complete model")
        return result

    def transform_weights(self, weights, model_config):
        config = _dimensions(model_config.hf_config.get_text_config())
        weights = convert_ple(weights, config)
        weights = convert_hc_norm(weights, config)
        weights = decode_final_hc(weights, config)
        return split_experts(join_indexer_parts(decode_hc(weights, config), config), config)
