"""Behavioral checks for the isolated Qwen4 GGUF vision capability."""

import copy
import json
import os
import threading

import numpy as np
import pytest
import torch
from gguf import GGMLQuantizationType, GGUFWriter
from qwen4_gguf_mmproj.atoms.build_vision_tensor_spec import build
from qwen4_gguf_mmproj.atoms.transform_vision_weights import transform
from qwen4_gguf_mmproj.atoms.validate_plugin_api_hashes import (
    _EXPECTED,
)
from qwen4_gguf_mmproj.atoms.validate_plugin_api_hashes import (
    validate as validate_hashes,
)
from qwen4_gguf_mmproj.atoms.validate_runtime_versions import (
    validate as validate_versions,
)
from qwen4_gguf_mmproj.atoms.validate_vision_tensor_spec import validate
from qwen4_gguf_mmproj.atoms.validate_vllm_api_hashes import _EXPECTED as VLLM_HASHES
from qwen4_gguf_mmproj.atoms.validate_vllm_api_hashes import (
    validate as validate_vllm_hashes,
)
from qwen4_gguf_mmproj.loader_overlay import route_vision_only
from qwen4_gguf_mmproj.qwen4_mmproj_adapter import inspect_plan, vision_weights
from qwen4_gguf_mmproj.vision_only_plugin_adapter import Qwen4VisionOnlyAdapter
from vllm_gguf_plugin import loader
from vllm_gguf_plugin.gguf_files import GGUFModelFiles

from vllm.config.load import LoadConfig
from vllm.models.qwen4_exp.config import Qwen4ExpConfig


@pytest.fixture
def vision_fixture(tmp_path):
    config = {
        "depth": 1,
        "hidden_size": 4,
        "intermediate_size": 8,
        "num_heads": 2,
        "in_channels": 3,
        "patch_size": 2,
        "temporal_patch_size": 2,
        "spatial_merge_size": 2,
        "out_hidden_size": 4,
        "num_position_embeddings": 4,
        "deepstack_visual_indexes": [],
    }
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({"vision_config": config}), encoding="utf-8")
    path = tmp_path / "vision.gguf"
    writer = GGUFWriter(str(path), "clip")
    writer.add_string("general.type", "mmproj")
    writer.add_string("general.name", "synthetic")
    writer.add_bool("clip.has_vision_encoder", True)
    writer.add_string("clip.projector_type", "qwen3vl_merger")
    for key, value in {
        "clip.vision.image_size": 4,
        "clip.vision.patch_size": 2,
        "clip.vision.embedding_length": 4,
        "clip.vision.feed_forward_length": 8,
        "clip.vision.block_count": 1,
        "clip.vision.attention.head_count": 2,
        "clip.vision.spatial_merge_size": 2,
        "clip.vision.projection_dim": 4,
    }.items():
        writer.add_uint32(key, value)
    writer.add_array("clip.vision.is_deepstack_layers", [False])
    for index, (name, (shape, dtype)) in enumerate(build(config).items()):
        shape = tuple(reversed(shape))
        if dtype == "F32":
            writer.add_tensor(name, np.full(shape, index + 1, dtype=np.float32))
        else:
            values = torch.full(shape, index + 1, dtype=torch.bfloat16)
            packed = values.view(torch.uint16).numpy().view(np.uint8)
            writer.add_tensor(name, packed, raw_dtype=GGMLQuantizationType.BF16)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return str(path), str(config_path), config


def _make_backbone(path, nonempty):
    writer = GGUFWriter(str(path), "qwen4exp")
    if nonempty:
        writer.add_tensor("token_embd.weight", np.ones((2, 2), dtype=np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def test_synthetic_plugin_stream_joins_temporal_patch(vision_fixture):
    mmproj, config_path, _ = vision_fixture
    inventory, mapping = inspect_plan(mmproj, config_path)
    weights = dict(vision_weights(mmproj, config_path))
    assert len(inventory["tensors"]) == len(mapping) == 22
    assert len(weights) == 21
    patch = weights["model.visual.patch_embed.proj.weight"]
    assert tuple(patch.shape) == (4, 3, 2, 2, 2)
    assert patch.dtype == torch.float32
    assert not torch.equal(patch[:, :, 0], patch[:, :, 1])


def test_unsupported_missing_duplicate_or_wrong_tensors_fail_closed(vision_fixture):
    mmproj, config_path, config = vision_fixture
    inventory, mapping = inspect_plan(mmproj, config_path)
    descriptors, specs = inventory["tensors"], build(config)
    cases = [
        descriptors[:-1],
        descriptors + [dict(descriptors[0], name="v.blk.0.unknown")],
        descriptors + [descriptors[0]],
    ]
    wrong_shape = copy.deepcopy(descriptors)
    wrong_shape[0]["shape"] = [999]
    cases.append(wrong_shape)
    wrong_dtype = copy.deepcopy(descriptors)
    wrong_dtype[0]["dtype"] = "IQ4_NL"
    cases.append(wrong_dtype)
    for case in cases:
        with pytest.raises(ValueError):
            validate(case, specs)
    with pytest.raises(ValueError):
        build(dict(config, deepstack_visual_indexes=[0]))
    with pytest.raises(ValueError):
        list(transform([("unexpected", torch.zeros(1))], descriptors, mapping))
    with pytest.raises(ValueError):
        list(transform([], descriptors, mapping))


def test_version_and_plugin_api_changes_fail_closed():
    versions = {
        "vllm": "0.30.0+rocm723",
        "vllm-gguf-plugin": "0.0.5",
        "gguf": "0.19.0",
        "torch": "2.12.0+git6bbd260",
    }
    validate_versions(versions)
    validate_versions({**versions, "vllm-gguf-plugin": "0.0.5+pairedq8"})
    validate_versions({**versions, "vllm-gguf-plugin": "0.0.5+pairedq8.outputwide"})
    with pytest.raises(RuntimeError):
        validate_versions({**versions, "vllm-gguf-plugin": "0.0.5+other"})
    validate_versions(dict(versions, vllm="0.30.0+rocm723.thauter.1d2585012"))
    for invalid in (
        "0.31.0",
        "0.30.0+rocm723.thauter.1d258501",
        "0.30.0+rocm723.thauter.1d258501g",
        "0.30.0+rocm723.thauter.1d2585012.extra",
        "0.30.0+rocm724.thauter.1d2585012",
        None,
    ):
        with pytest.raises(RuntimeError):
            validate_versions(dict(versions, vllm=invalid))
    with pytest.raises(RuntimeError):
        validate_versions(dict(versions, gguf="0.19.1"))
    validate_hashes(dict(_EXPECTED))
    with pytest.raises(RuntimeError):
        validate_hashes(dict(_EXPECTED, loader="changed"))
    validate_vllm_hashes(dict(VLLM_HASHES))
    with pytest.raises(RuntimeError):
        validate_vllm_hashes(dict(VLLM_HASHES, model="changed"))


def test_actual_upstream_loader_overlay_fails_closed_on_text(tmp_path, vision_fixture):
    mmproj, _, vision_config = vision_fixture
    empty_path, text_path = tmp_path / "empty.gguf", tmp_path / "text.gguf"
    _make_backbone(empty_path, False)
    _make_backbone(text_path, True)
    config = Qwen4ExpConfig(vision_config=vision_config)
    model_config = type("ModelConfig", (), {"hf_config": config})()
    runner = loader.GGUFModelLoader(LoadConfig())
    runner._prepare_model_files = lambda _: GGUFModelFiles((str(empty_path),), mmproj)
    original = loader.get_weights_adapter
    adapter = Qwen4VisionOnlyAdapter()
    with route_vision_only(adapter):
        assert loader.get_weights_adapter(config) is adapter
        observed = []
        thread = threading.Thread(
            target=lambda: observed.append(
                type(loader.get_weights_adapter(config)).__name__
            )
        )
        thread.start()
        thread.join()
        assert observed == ["TransformersGGUFWeightsAdapter"]
        chosen, plan = runner._prepare_adapter(model_config)
        assert chosen is adapter and len(plan.name_map) == 22
        assert len(list(runner._iter_weights(chosen, plan, model_config))) == 21
        with pytest.raises(RuntimeError), route_vision_only(adapter):
            pass
    assert loader.get_weights_adapter is original
    runner._prepare_model_files = lambda _: GGUFModelFiles((str(text_path),), mmproj)
    with (
        pytest.raises(ValueError, match="nonempty text backbone"),
        route_vision_only(adapter),
    ):
        runner._prepare_adapter(model_config)
    assert loader.get_weights_adapter is original
    with pytest.raises(ValueError, match="vision mapping must be prepared"):
        adapter.transform_weights(iter(()), model_config)


@pytest.mark.skipif(
    not os.environ.get("QWEN4_MMPROJ") or not os.environ.get("QWEN4_CONFIG"),
    reason="real GGUF and config paths are explicitly opt-in",
)
def test_real_mmproj_metadata_plan_matches_334_tensors():
    inventory, mapping = inspect_plan(
        os.environ["QWEN4_MMPROJ"], os.environ["QWEN4_CONFIG"]
    )
    assert len(inventory["tensors"]) == len(mapping) == 334
    assert len(set(mapping.values())) == 334


def test_composition_preserves_text_and_vision_and_dense_exclusions(vision_fixture):
    from qwen4_gguf_mmproj.integration import combined_weights, prepare_vision

    mmproj, config_path, _ = vision_fixture
    plan = prepare_vision(mmproj, config_path)
    expected = {
        "visual.blocks.0.attn.qkv",
        "visual.blocks.0.attn.proj",
        "visual.blocks.0.mlp.linear_fc1",
        "visual.blocks.0.mlp.linear_fc2",
        "visual.merger.linear_fc1",
        "visual.merger.linear_fc2",
    }
    assert set(plan["unquantized_modules"]) == expected
    text = [
        ("model.language_model.layers.0.test.weight", torch.ones(1)),
        ("lm_head.weight", torch.zeros(1)),
    ]
    weights = list(combined_weights(iter(text), plan))
    assert [name for name, _ in weights[:2]] == [name for name, _ in text]
    assert len(weights) == 23
    assert all(name.startswith("model.visual.") for name, _ in weights[2:])


def test_composition_rejects_wrong_namespace_and_changed_source(vision_fixture):
    from qwen4_gguf_mmproj.integration import combined_weights, prepare_vision

    mmproj, config_path, _ = vision_fixture
    plan = prepare_vision(mmproj, config_path)
    with pytest.raises(ValueError, match="unexpected text weight namespace"):
        list(combined_weights(iter([("model.visual.fake", torch.ones(1))]), plan))
    source = os.stat(mmproj)
    os.utime(mmproj, ns=(source.st_atime_ns, source.st_mtime_ns + 1_000_000))
    with pytest.raises(ValueError, match="mmproj changed"):
        combined_weights(iter(()), plan)
