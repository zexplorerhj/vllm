# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Build a text-only view of the Ling Max DSpark bundle without copying weights."""

import argparse
import json
from pathlib import Path


def normalize(bundle):
    draft = bundle["dspark_config"]
    cfg = {**bundle["text_config"], **draft}
    layers = draft["target_layer_ids"]
    depth = draft["num_target_layers"]
    if (
        draft["architectures"] != ["LingV3ForCausalLMDSparkMLA"]
        or depth != bundle["text_config"]["num_hidden_layers"]
        or not layers
        or sorted(set(layers)) != layers
        or layers[0] < 0
        or layers[-1] >= depth
        or draft["target_attn_input_strategy"] != "mixed"
        or not draft["target_attn_input"]
        or draft["markov_head_type"] != "vanilla"
    ):
        raise ValueError("Incompatible Ling MLA DSpark bundle")
    for key in list(cfg):
        if key.startswith("index_") or key in {
            "layer_types",
            "quantization_config",
            "partial_rotary_factor",
            "layer_group_size",
            "num_experts",
            "use_qk_norm",
        }:
            cfg.pop(key)
    cfg.update(
        model_type="k3_dspark",
        target_depth=depth,
        target_hidden_size=cfg["hidden_size"],
        num_target_layers=len(layers),
        eagle_aux_hidden_state_layer_ids=layers,
        n_routed_experts=draft["num_experts"],
        n_shared_experts=1,
        num_experts=draft["num_experts"],
        n_group=1,
        topk_group=1,
        is_causal=False,
        sample_from_anchor=True,
        enable_confidence_head=True,
        use_aux_hidden_state=True,
        rope_parameters={"rope_type": "default", "rope_theta": cfg["rope_theta"]},
    )
    return cfg


def prepare(src: Path, dst: Path):
    cfg = normalize(json.loads((src / "config.json").read_text()))
    dst.mkdir(parents=True, exist_ok=True)
    weights = dst / "model.safetensors"
    real = (src / "draft_model.safetensors").resolve(strict=True)
    if not weights.is_symlink():
        weights.symlink_to(real)
    if weights.resolve() != real:
        raise ValueError("Existing draft symlink points to a different checkpoint")
    (dst / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", type=Path)
    parser.add_argument("dst", type=Path)
    args = parser.parse_args()
    prepare(args.src, args.dst)
