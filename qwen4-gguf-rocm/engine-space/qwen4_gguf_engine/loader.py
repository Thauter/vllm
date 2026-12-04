"""vLLM entry point for the local Qwen4 text-only GGUF loader."""

from pathlib import Path

from qwen4_ple.atoms.execution_mode import DECODE_GRAPH_MAX_CONTEXT, allows
from vllm_gguf_plugin.quantization import GGUFConfig, recursive_replace_vocab_modules
from vllm_gguf_plugin.weight_utils import (
    get_gguf_shard_files,
    get_gguf_unquantized_params,
)

from vllm.config import ModelConfig, VllmConfig
from vllm.config.load import LoadConfig
from vllm.logger import init_logger
from vllm.model_executor.model_loader import register_model_loader
from vllm.model_executor.model_loader.base_loader import BaseModelLoader
from vllm.platforms import current_platform

from .atoms.verify_loaded_parameters import verify
from .contracts.plan_to_weight_stream import iter_weights
from .contracts.quantization_to_ple import configure
from .contracts.shards_to_inventory import prepare
from .contracts.text_to_multimodal_stream import combine
from .contracts.text_to_multimodal_stream import prepare as prepare_vision

LOAD_FORMAT = "qwen4_gguf_rocm"
logger = init_logger(__name__)


class Qwen4GGUFLoader(BaseModelLoader):
    def __init__(self, load_config: LoadConfig) -> None:
        super().__init__(load_config)
        extra = load_config.model_loader_extra_config
        if (
            not {"checkpoint_index"}
            <= set(extra)
            <= {"checkpoint_index", "mmproj", "ple_storage", "decode_graphs"}
        ):
            raise ValueError("Unexpected Qwen4 GGUF loader options")
        self.ple_storage = extra.get("ple_storage", "disk")
        if self.ple_storage not in ("disk", "resident"):
            raise ValueError("ple_storage must be disk or resident")
        self.decode_graphs = extra.get("decode_graphs", False)
        if type(self.decode_graphs) is not bool:
            raise ValueError("decode_graphs must be a boolean")
        if self.decode_graphs and self.ple_storage != "resident":
            raise ValueError("Decode graphs require resident PLE")
        self.index = Path(extra["checkpoint_index"])
        self.mmproj = Path(extra["mmproj"]) if "mmproj" in extra else None
        self.vision_plan = None
        self.mapping = None
        self.paths = None

    @staticmethod
    def _shards(model_config: ModelConfig) -> tuple[str, ...]:
        first = model_config.model_weights
        if not first or not Path(first).is_file() or not first.endswith(".gguf"):
            raise ValueError("Qwen4 GGUF loader requires a local GGUF first shard")
        shards = tuple(get_gguf_shard_files(first))
        if len(shards) != 2 or shards[0] != first:
            raise ValueError("Select the first of two canonical Qwen4 GGUF shards")
        return shards

    def download_model(self, model_config: ModelConfig) -> None:
        self._shards(model_config)

    def create_model(
        self, vllm_config: VllmConfig, model_config: ModelConfig, prefix: str = ""
    ):
        with configure(
            self.paths,
            vllm_config,
            storage=self.ple_storage,
            decode_graphs=self.decode_graphs,
        ):
            model = super().create_model(vllm_config, model_config, prefix)
        recursive_replace_vocab_modules(model, vllm_config.quant_config, prefix=prefix)
        return model

    def load_weights(self, model, model_config: ModelConfig) -> None:
        if self.paths is None or self.mapping is None:
            raise ValueError("Qwen4 GGUF requires a fresh checked load plan")
        weights = iter_weights(self.paths, self.mapping, model_config)
        if self.vision_plan is not None:
            weights = combine(weights, self.vision_plan)
        loaded = model.load_weights(weights)
        verify(dict(model.named_parameters()), loaded)

    def load_model(
        self, vllm_config: VllmConfig, model_config: ModelConfig, prefix: str = ""
    ):
        quant = vllm_config.quant_config
        multimodal = model_config.multimodal_config
        if (
            not current_platform.is_rocm()
            or not isinstance(quant, GGUFConfig)
            or multimodal is None
            or multimodal.language_model_only != (self.mmproj is None)
            or vllm_config.parallel_config.world_size != 1
            or model_config.enforce_eager == self.decode_graphs
            or (self.decode_graphs and not vllm_config.use_v2_model_runner)
            or not allows(
                vllm_config.compilation_config, decode_graphs=self.decode_graphs
            )
        ):
            raise ValueError(
                "Qwen4 GGUF requires single-GPU ROCm with explicit modality "
                "and its selected execution mode"
            )
        if self.decode_graphs and model_config.max_model_len > DECODE_GRAPH_MAX_CONTEXT:
            raise ValueError(
                f"Decode graphs support context limits up to {DECODE_GRAPH_MAX_CONTEXT}"
            )
        spec = vllm_config.speculative_config
        if spec is not None:
            from qwen4_mtp.loader import LOAD_FORMAT as MTP_LOAD_FORMAT

            if (
                spec.method != "mtp"
                or spec.num_speculative_tokens != 1
                or spec.draft_load_config is None
                or spec.draft_load_config.load_format != MTP_LOAD_FORMAT
                or spec.draft_load_config.model_loader_extra_config.get(
                    "decode_graphs", False
                )
                is not self.decode_graphs
            ):
                raise ValueError("Unsupported Qwen4 GGUF MTP configuration")
        text = model_config.hf_config.get_text_config()
        self.paths = self._shards(model_config)
        self.mapping = prepare(self.paths, text, self.index)
        logger.info("Mapped %d Qwen4 GGUF backbone tensors", len(self.mapping))
        # These shards contain an explicitly untied LM head.
        if self.mapping.get("output.weight") != "lm_head.weight":
            raise ValueError("Missing checkpoint LM head")
        text.tie_word_embeddings = False
        dense = get_gguf_unquantized_params(list(self.paths))
        quant.unquantized_modules.extend(
            self.mapping[name]
            .removesuffix(".weight")
            .replace("model.language_model.", "language_model.model.", 1)
            for name in dense
            if name in self.mapping and self.mapping[name].endswith(".weight")
        )
        # The plugin sees split indexer input names but the model constructs
        # an ordinary BF16 linear for their fused result.
        quant.unquantized_modules.extend(
            f"language_model.model.layers.{i}.self_attn.indexer.index_qk_proj"
            for i, layer in enumerate(text.layer_types)
            if layer == "full_attention"
        )
        if self.mmproj is not None:
            self.vision_plan = prepare_vision(self.mmproj, model_config)
            quant.unquantized_modules.extend(self.vision_plan["unquantized_modules"])
        return super().load_model(vllm_config, model_config, prefix)


def register() -> None:
    register_model_loader(LOAD_FORMAT)(Qwen4GGUFLoader)
