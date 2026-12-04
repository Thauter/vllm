"""Opt-in experimental vLLM loader for a single Qwen4 GGUF MTP draft."""

import json
from pathlib import Path

import torch
from qwen4_ple.atoms.execution_mode import allows
from vllm_gguf_plugin.quantization import GGUFConfig, recursive_replace_vocab_modules
from vllm_gguf_plugin.weight_utils import get_gguf_shard_files

from qwen4_mtp.atoms.assess_mtp_coverage import assess
from qwen4_mtp.atoms.read_mtp_metadata import read_mtp_metadata
from qwen4_mtp.atoms.verify_draft_loaded import verify
from qwen4_mtp.contracts.gguf_to_draft_weights import run as make_weights
from qwen4_mtp.contracts.metadata_to_mtp_block_map import run as map_block
from vllm.config import replace
from vllm.model_executor.model_loader import register_model_loader
from vllm.model_executor.model_loader.base_loader import BaseModelLoader
from vllm.platforms import current_platform

LOAD_FORMAT = "qwen4_gguf_rocm_mtp"


class Qwen4GGUFMTPDraftLoader(BaseModelLoader):
    def __init__(self, load_config):
        super().__init__(load_config)
        extra = load_config.model_loader_extra_config
        if (
            not {"checkpoint_index"}
            <= set(extra)
            <= {"checkpoint_index", "decode_graphs"}
        ):
            raise ValueError("MTP draft requires checkpoint_index")
        self.decode_graphs = extra.get("decode_graphs", False)
        if type(self.decode_graphs) is not bool:
            raise ValueError("decode_graphs must be a boolean")
        self.index = Path(extra["checkpoint_index"])
        self.path = None
        self.names = None
        self.text = None
        self.dtype = None

    @staticmethod
    def _first(model_config):
        path = model_config.model_weights
        if not path or not Path(path).is_file() or not path.endswith(".gguf"):
            raise ValueError("MTP draft requires the first GGUF shard")
        shards = tuple(get_gguf_shard_files(path))
        if len(shards) != 2 or shards[0] != path:
            raise ValueError("MTP draft requires the first of two GGUF shards")
        return path

    def download_model(self, model_config):
        self._first(model_config)

    def create_model(self, vllm_config, model_config, prefix=""):
        model = super().create_model(vllm_config, model_config, prefix)
        recursive_replace_vocab_modules(model, vllm_config.quant_config, prefix=prefix)
        return model

    def load_weights(self, model, model_config):
        if self.path is None or self.names is None or self.text is None:
            raise ValueError("MTP draft load plan is not initialized")
        weights = make_weights(
            self.path, self.text, self.names, dtype=self.dtype, device="cuda"
        )
        loaded = model.load_weights(weights)
        verify(dict(model.named_parameters()), loaded)

    def load_model(self, vllm_config, model_config, prefix=""):
        if (
            not current_platform.is_rocm()
            or not isinstance(vllm_config.quant_config, GGUFConfig)
            or vllm_config.speculative_config is None
            or vllm_config.parallel_config.world_size != 1
            or model_config.enforce_eager == self.decode_graphs
            or (self.decode_graphs and not vllm_config.use_v2_model_runner)
            or not allows(
                vllm_config.compilation_config, decode_graphs=self.decode_graphs
            )
            or model_config.dtype not in (torch.bfloat16, torch.float16)
        ):
            raise ValueError(
                "MTP draft requires single-GPU ROCm GGUF in its selected execution mode"
            )
        self.path = self._first(model_config)
        with self.index.open(encoding="utf-8") as source:
            index = json.load(source)
        if not isinstance(index.get("weight_map"), dict):
            raise ValueError("invalid MTP checkpoint index")
        self.names = frozenset(index["weight_map"])
        config = model_config.hf_config.get_text_config()
        self.text = config.to_dict()
        self.dtype = model_config.dtype
        metadata = read_mtp_metadata(self.path)
        assess(metadata, self.text)
        map_block(metadata, self.text, self.names)
        if model_config is not vllm_config.speculative_config.draft_model_config:
            raise ValueError("MTP loader requires the configured draft model")
        layer = self.text["num_hidden_layers"]
        draft_config = replace(vllm_config, model_config=model_config)
        draft_config.quant_config = GGUFConfig(
            unquantized_modules=[
                f"mtp.layers.{layer}.self_attn.indexer.index_qk_proj",
                f"mtp.layers.{layer}.mlp.gate",
                f"mtp.layers.{layer}.mlp.shared_expert_gate",
            ]
        )
        return super().load_model(draft_config, model_config, prefix)


def register():
    register_model_loader(LOAD_FORMAT)(Qwen4GGUFMTPDraftLoader)
