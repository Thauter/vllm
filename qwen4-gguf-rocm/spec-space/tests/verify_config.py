"""Configuration-only check for implicit Qwen4 GGUF MTP on the fork."""

import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from vllm_gguf_plugin import register
from vllm_gguf_plugin.quantization.config import GGUFConfig

from vllm.config import ParallelConfig, VllmConfig
from vllm.config.speculative import SpeculativeConfig
from vllm.engine.arg_utils import EngineArgs
from vllm.models.qwen4_exp.amd.mtp import _make_draft_vllm_config
from vllm.v1.worker.gpu.spec_decode.eagle.utils import _select_draft_load_config
from vllm.v1.worker.gpu.spec_decode.speculator import _hc_residual_multiplier


def main(config_dir, first_shard, checkpoint_index):
    register()
    with TemporaryDirectory(prefix="qwen4-mtp-config-source-") as directory:
        args = EngineArgs(
            model=directory,
            model_weights=first_shard,
            hf_config_path=config_dir,
            tokenizer=config_dir,
            skip_tokenizer_init=True,
            config_format="hf",
            quantization="gguf",
            dtype="bfloat16",
            language_model_only=True,
            max_model_len=128,
            enforce_eager=True,
        )
        target = args.create_model_config()
        assert target.model == directory
        assert target.model_weights == first_shard
        assert target.hf_config_path == config_dir
        spec = SpeculativeConfig(
            method="mtp",
            num_speculative_tokens=1,
            target_model_config=target,
            target_parallel_config=ParallelConfig(),
            draft_load_config={
                "load_format": "qwen4_gguf_rocm_mtp",
                "model_loader_extra_config": {"checkpoint_index": checkpoint_index},
            },
        )
        draft = spec.draft_model_config
        assert draft.model == directory
        assert draft.hf_config_path == config_dir
        assert draft.model_weights == first_shard
        assert draft.hf_config.model_type == "qwen4_exp_mtp"
        assert draft.hf_config.architectures == ["Qwen4ExpMTP"]
        assert draft.quantization == "gguf"
        assert spec.draft_load_config.load_format == "qwen4_gguf_rocm_mtp"
        assert spec.draft_load_config.model_loader_extra_config == {
            "checkpoint_index": checkpoint_index
        }
        assert target.hf_config.model_type == "qwen4_exp"
        explicit = SpeculativeConfig(
            method="mtp",
            model=config_dir,
            num_speculative_tokens=1,
            quantization="gguf",
            target_model_config=target,
            target_parallel_config=ParallelConfig(),
        )
        assert explicit.draft_model_config.model == config_dir
        assert explicit.draft_model_config.model_weights == ""
        assert explicit.draft_model_config.hf_config_path is None
        assert _hc_residual_multiplier(draft.hf_config) == 4
        for mult, count in ((1, 4), (0, 0)):
            bad = SimpleNamespace(
                model_type="qwen4_exp_mtp",
                hc_mult=mult,
                text_config=SimpleNamespace(hc_count=count),
            )
            try:
                _hc_residual_multiplier(bad)
                raise AssertionError("invalid V2 HC multiplier must fail")
            except ValueError:
                pass
        assert _hc_residual_multiplier(SimpleNamespace(model_type="unrelated")) == 1
        config = VllmConfig(model_config=draft, speculative_config=spec)
        with patch(
            "vllm.v1.worker.gpu.spec_decode.eagle.utils.get_pp_safe_draft_load_config",
            side_effect=lambda load_config: load_config,
        ):
            assert _select_draft_load_config(config) is spec.draft_load_config
            draft_load = spec.draft_load_config
            unrelated = SimpleNamespace(load_format="other")
            config.speculative_config.draft_load_config = unrelated
            assert _select_draft_load_config(config) is config.load_config
            config.speculative_config.draft_load_config = draft_load
        prepared = GGUFConfig(unquantized_modules=["mtp.layers.40.mlp.gate"])
        config.quant_config = prepared
        returned = _make_draft_vllm_config(config, 40)
        assert returned.quant_config is prepared
        assert "mtp.layers.40.mlp.gate" in prepared.unquantized_modules
        config.quant_config = None
        try:
            _make_draft_vllm_config(config, 40)
            raise AssertionError("missing prepared draft quant config must fail")
        except ValueError:
            pass
        target_config = VllmConfig(model_config=target, speculative_config=spec)
        target_config.quant_config = GGUFConfig(unquantized_modules=["target_only"])
        separate = GGUFConfig(unquantized_modules=["new_draft"])
        with patch(
            "vllm.models.qwen4_exp.amd.mtp.get_draft_quant_config",
            return_value=separate,
        ):
            returned = _make_draft_vllm_config(target_config, 40)
        assert returned.quant_config is separate
        assert target_config.quant_config.unquantized_modules == ["target_only"]
        print("PASS independent HF config, first GGUF shard, MTP draft loader options")
        print("PASS Qwen4 MTP V2 hidden width and prepared draft quant config")
        print("Configuration only; no draft weights or speculative decoding tested")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit(
            "usage: verify_config.py CONFIG_DIR FIRST_SHARD CHECKPOINT_INDEX"
        )
    main(*sys.argv[1:])
