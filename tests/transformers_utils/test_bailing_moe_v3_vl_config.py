# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import copy
import json
from pathlib import Path
from typing import Any

import pytest
from transformers import AutoConfig

from vllm.transformers_utils.config import get_config, uses_mrope
from vllm.transformers_utils.configs.bailing_moe_v3_vl import (
    BailingMoeV3TextConfig,
    BailingMoeV3VisionConfig,
    BailingMoeV3VLConfig,
)


def _bailing_v3_vl_config() -> dict[str, Any]:
    return {
        "architectures": ["BailingMoeV3VLForConditionalGeneration"],
        "auto_map": {
            "AutoConfig": ("configuration_bailing_moe_v3_vl.BailingMoeV3VLConfig")
        },
        "model_type": "bailing_moe_v3_vl",
        "mrope_section": [8, 12, 12],
        "text_config": {
            "num_hidden_layers": 42,
            "layer_group_size": 6,
            "rope_theta": 6_000_000,
        },
        "vision_config": {"disable_merger_proj": True},
    }


def _write_config(path: Path, config: dict[str, Any]) -> None:
    path.mkdir()
    (path / "config.json").write_text(json.dumps(config), encoding="utf-8")


def test_ling_vl_normalizes_expert_format_in_nested_text_config(tmp_path):
    from vllm.config import LoadConfig, ModelConfig, VllmConfig

    raw = _bailing_v3_vl_config()
    raw["text_config"]["quantization_config"] = {
        "quant_method": "mxfp8",
        "routed_experts_quant_method": "mxfp4",
    }
    model_path = tmp_path / "model"
    _write_config(model_path, raw)
    model = ModelConfig(
        model=str(model_path), dtype="bfloat16", skip_tokenizer_init=True
    )
    normalized = model.hf_text_config.quantization_config
    assert normalized == {"quant_method": "mxfp8", "moe_quant_algo": "MXFP4"}
    assert model.model_arch_config.quantization_config == normalized
    assert (
        VllmConfig._get_quantization_config(model, LoadConfig()).moe_quant_algo
        == "MXFP4"
    )


def test_max_vl_preserves_explicit_94_layer_schedule():
    schedule = [0 if (i + 1) % 8 == 0 or i == 93 else 1 for i in range(94)]
    config = BailingMoeV3VLConfig(
        text_config={
            "num_hidden_layers": 94,
            "layer_group_size": schedule,
            "qk_rope_head_dim": 64,
            "partial_rotary_factor": 0.5,
            "rope_theta": 6_000_000,
            "index_compress_ratio": 4,
        },
        mrope_section=[8, 12, 12],
        vision_config={"hidden_size": 1152, "disable_merger_proj": True},
    )
    assert config.text_config.layer_types == [
        "linear_attention" if kind else "full_attention" for kind in schedule
    ]
    assert config.text_config.layer_types.count("full_attention") == 12
    assert config.text_config.rope_parameters["mrope_section"] == [8, 12, 12]
    assert config.vision_config.out_hidden_size == 4608
    assert schedule[88:94] == [1, 1, 1, 1, 1, 0]


@pytest.mark.parametrize("schedule", [[1, 0], [1, 0, 2], [1, True, 0]])
def test_max_vl_rejects_invalid_explicit_layer_schedule(schedule):
    with pytest.raises(ValueError, match="layer_group_size"):
        BailingMoeV3TextConfig(num_hidden_layers=3, layer_group_size=schedule)


@pytest.mark.parametrize("disable_merger_proj", [False, True])
def test_bailing_v3_vl_config_loads_without_remote_code(
    tmp_path: Path, disable_merger_proj: bool
):
    model_path = tmp_path / "model"
    config_dict = _bailing_v3_vl_config()
    config_dict["vision_config"]["disable_merger_proj"] = disable_merger_proj
    _write_config(model_path, config_dict)

    config = get_config(model_path, trust_remote_code=False)

    assert isinstance(config, BailingMoeV3VLConfig)
    assert isinstance(config.text_config, BailingMoeV3TextConfig)
    assert isinstance(config.vision_config, BailingMoeV3VisionConfig)
    assert isinstance(
        AutoConfig.from_pretrained(model_path, trust_remote_code=False),
        BailingMoeV3VLConfig,
    )
    assert config.mrope_section == [8, 12, 12]
    assert uses_mrope(config)

    text_config = config.text_config
    assert text_config.model_type == "bailing_hybrid"
    assert text_config.architectures == ["BailingMoeV3ForCausalLM"]
    assert text_config.rope_parameters["mrope_section"] == [8, 12, 12]
    assert text_config.rope_parameters["rope_theta"] == 6_000_000
    assert text_config.layer_types.count("linear_attention") == 35
    assert [
        layer_idx
        for layer_idx, layer_type in enumerate(text_config.layer_types)
        if layer_type == "full_attention"
    ] == [5, 11, 17, 23, 29, 35, 41]
    assert config.vision_config.disable_merger_proj is disable_merger_proj
    assert config.vision_config.out_hidden_size == (
        4608 if disable_merger_proj else 3584
    )
    assert config.vision_config.deepstack_visual_indexes == (
        [] if disable_merger_proj else [8, 16, 24]
    )

    normalized = config.to_dict()
    restored = BailingMoeV3VLConfig.from_dict(normalized)
    assert isinstance(restored.text_config, BailingMoeV3TextConfig)
    assert isinstance(restored.vision_config, BailingMoeV3VisionConfig)
    assert restored.to_dict() == normalized


def test_bailing_v3_vl_config_accepts_explicit_video_rope():
    config_dict = _bailing_v3_vl_config()
    params = {
        "rope_type": "video_rope",
        "rope_theta": 6_000_000,
        "mrope_section": [8, 12, 12],
        "video_rope": True,
    }
    config_dict["text_config"].update(rope_parameters=params, rope_scaling=params)
    config = BailingMoeV3VLConfig(**config_dict)
    actual = config.text_config.rope_parameters
    assert actual["rope_type"] == "default"
    assert actual["video_rope"] is True
    assert actual["mrope_section"] == params["mrope_section"]
    assert actual["rope_theta"] == params["rope_theta"]
    assert params["rope_type"] == "video_rope"


def test_bailing_v3_vl_config_preserves_explicit_nested_values():
    config_dict = _bailing_v3_vl_config()
    config_dict["architectures"] = ["CustomBailingVLForConditionalGeneration"]
    text_config = config_dict["text_config"]
    text_config["architectures"] = ["CustomBailingForCausalLM"]
    text_config["layer_types"] = (["linear_attention"] * 5 + ["full_attention"]) * 7
    text_config["rope_theta"] = 1_000_000
    text_config["rope_parameters"] = {
        "rope_type": "default",
        "rope_theta": 1_000_000,
        "mrope_section": [8, 12, 12],
    }
    original = copy.deepcopy(config_dict)

    config = BailingMoeV3VLConfig(**config_dict)

    assert config_dict == original
    assert config.architectures == ["CustomBailingVLForConditionalGeneration"]
    assert config.text_config.architectures == ["CustomBailingForCausalLM"]
    assert config.text_config.layer_types == text_config["layer_types"]
    assert config.text_config.rope_parameters["rope_theta"] == 1_000_000
    assert config.text_config.rope_parameters["mrope_section"] == [8, 12, 12]


@pytest.mark.parametrize(
    ("top_sections", "text_sections"),
    [([8, 12, 12], None), (None, [8, 12, 12])],
    ids=["top-level", "inherited"],
)
def test_bailing_v3_vl_config_normalizes_config_instance(top_sections, text_sections):
    text_config = BailingMoeV3TextConfig(mrope_section=text_sections)
    config = BailingMoeV3VLConfig(text_config=text_config, mrope_section=top_sections)

    assert config.text_config is text_config
    assert config.mrope_section == [8, 12, 12]
    assert text_config.rope_parameters["mrope_section"] == [8, 12, 12]


@pytest.mark.parametrize("field", ["mrope_section", "rope_parameters"])
def test_bailing_v3_vl_config_loads_nested_mrope_section(tmp_path: Path, field: str):
    config_dict = _bailing_v3_vl_config()
    sections = config_dict.pop("mrope_section")
    config_dict["text_config"][field] = (
        sections if field == "mrope_section" else {"mrope_section": sections}
    )
    model_path = tmp_path / "model"
    _write_config(model_path, config_dict)

    config = get_config(model_path, trust_remote_code=False)

    assert config.mrope_section == sections
    assert config.text_config.rope_parameters["mrope_section"] == sections


def test_bailing_v3_text_config_trailing_and_legacy_layers():
    expected = ["linear_attention", "linear_attention", "full_attention"] * 2 + [
        "full_attention"
    ] * 2
    text_config = BailingMoeV3TextConfig(
        num_hidden_layers=8,
        layer_group_size=3,
    )
    assert text_config.layer_types == expected

    text_config = BailingMoeV3TextConfig(
        num_hidden_layers=8,
        layer_group_size=3,
        layers_block_type=["mamba", "mamba", "attention"] * 2 + ["attention"] * 2,
    )
    assert text_config.layer_types == expected


def test_bailing_v3_vl_config_rejects_invalid_values():
    with pytest.raises(ValueError, match="layer_group_size must be positive"):
        BailingMoeV3TextConfig(layer_group_size=0)

    with pytest.raises(ValueError, match="must match the layer_group_size schedule"):
        BailingMoeV3TextConfig(
            num_hidden_layers=8,
            layer_group_size=3,
            layer_types=["full_attention"] * 8,
        )

    for field in ("mrope_section", "rope_parameters"):
        sections = [4, 14, 14]
        value = sections if field == "mrope_section" else {"mrope_section": sections}
        with pytest.raises(ValueError, match="conflicting M-RoPE sections"):
            BailingMoeV3VLConfig(
                text_config={field: value},
                mrope_section=[8, 12, 12],
            )


@pytest.mark.parametrize(
    "budget,ratio,pool",
    [(2048, 4, None), (2048, 4, 4), (512, 8, None), (None, 4, None), (2048, 4, 2)],
)
def test_bailing_csa_sparse_mla_pool_size(tmp_path, budget, ratio, pool):
    from vllm.config import ModelConfig

    raw = _bailing_v3_vl_config()
    text = raw["text_config"]
    text["index_compress_ratio"] = ratio
    if budget is not None:
        text["index_topk"] = budget
    if pool is not None:
        text["index_kpool"] = pool
    _write_config(tmp_path / "model", raw)

    def load():
        return ModelConfig(
            model=str(tmp_path / "model"), dtype="bfloat16", skip_tokenizer_init=True
        ).hf_text_config

    if pool is not None and pool != ratio:
        with pytest.raises(ValueError, match="index_kpool"):
            load()
        return
    cfg = load()
    assert getattr(cfg, "index_topk", None) == budget
    assert cfg.index_compress_ratio == ratio
    assert getattr(cfg, "index_kpool", None) == (ratio if budget else None)


@pytest.mark.parametrize("feature", ["use_attention_residual", "use_latent_moe"])
def test_max_integer_schedule_round_trip(feature):
    cfg = BailingMoeV3TextConfig(
        num_hidden_layers=94, layer_group_size=8, **{feature: True}
    )
    full = [i for i, kind in enumerate(cfg.layer_types) if kind == "full_attention"]
    assert full == [*range(7, 88, 8), 93]
    restored = BailingMoeV3TextConfig.from_dict(cfg.to_dict())
    assert restored.layer_types == cfg.layer_types


def test_max_layer_counts_use_standard_hybrid_config(tmp_path):
    from vllm.config import ModelConfig, ParallelConfig

    raw = _bailing_v3_vl_config()
    raw["text_config"].update(
        num_hidden_layers=94, layer_group_size=8, use_latent_moe=True
    )
    _write_config(tmp_path / "model", raw)
    model = ModelConfig(
        model=str(tmp_path / "model"), dtype="bfloat16", skip_tokenizer_init=True
    )
    parallel = ParallelConfig()
    assert model.get_num_layers_by_block_type(parallel, "attention") == 12
    assert model.get_num_layers_by_block_type(parallel, "linear_attention") == 82


@pytest.mark.parametrize(
    "fields,expected",
    [
        ({}, 128),
        ({"index_quant_group_size": 128}, 128),
        ({"index_quant_group_size": 32}, 32),
        ({"ling_csa_index_quant_group_size": 32}, 32),
        ({"index_quant_group_size": 32, "ling_csa_index_quant_group_size": 32}, 32),
        ({"index_quant_group_size": 128, "ling_csa_index_quant_group_size": 32}, None),
        ({"index_quant_group_size": 32, "index_compress_ratio": 1}, None),
        ({"index_quant_group_size": 64}, None),
        ({"index_quant_group_size": "32"}, None),
        ({"index_quant_group_size": 32.0}, None),
        ({"index_quant_group_size": None}, None),
    ],
)
def test_bailing_csa_index_group_size(tmp_path, fields, expected):
    from vllm.config import ModelConfig

    raw = _bailing_v3_vl_config()
    raw["text_config"].update(index_topk=2048, index_compress_ratio=4)
    raw["text_config"].update(fields)
    _write_config(tmp_path / "model", raw)

    def load():
        return ModelConfig(
            model=str(tmp_path / "model"), dtype="bfloat16", skip_tokenizer_init=True
        ).hf_text_config

    if expected is None:
        with pytest.raises(ValueError, match="index_quant_group_size"):
            load()
    else:
        assert load().index_quant_group_size == expected
