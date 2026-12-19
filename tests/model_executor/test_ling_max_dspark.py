# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise open groups across speculative rejection and ring wraparound."""

import pytest
import torch

from vllm.models.bailing_v3.nvidia.ops.csa import gather_verify_groups
from vllm.models.qwen4_exp.common.qsa_indexer import QSAIndexerMetadata


@pytest.mark.parametrize("accepted", range(6))
@pytest.mark.parametrize("prefix", [0, 1, 3, 10, 2047, 32750])
def test_verify_groups(prefix, accepted):
    ratio = 4
    ring = torch.zeros((3, 12, 2))
    pos = torch.zeros((3, 12, 3), dtype=torch.long)
    rng = torch.Generator().manual_seed(13)
    truth = torch.randn(prefix + 14, 2, generator=rng)

    def store(start, data):
        for j, row in enumerate(data, start):
            ring[1, j % 12] = row
            pos[1, j % 12] = torch.tensor([j, j + 10, j + 20])

    store(max(prefix - 12, 0), truth[max(prefix - 12, 0) : prefix])
    proposal = torch.randn(6, 2, generator=rng)
    proposal[: accepted + 1] = truth[prefix : prefix + accepted + 1]
    store(prefix, proposal)
    cursor = prefix + accepted + 1
    # A second request starts in this batch and cannot read request 0's rows.
    rows = torch.cat([truth[cursor : cursor + 6], truth[:4]])
    logical = torch.cat([torch.arange(cursor, cursor + 6), torch.arange(4)])
    starts = torch.tensor([0, 6, 10], dtype=torch.int32)
    meta = QSAIndexerMetadata(
        block_table=torch.tensor([[1], [2]], dtype=torch.int32),
        slot_mapping=torch.arange(10),
        seq_lens=torch.tensor([cursor + 6, 4]),
        query_start_loc=starts,
        token_to_req=torch.tensor([0] * 6 + [1] * 4, dtype=torch.int32),
        logical_positions=logical,
        visible_blocks=(logical + 1) // 4,
        k_work_metadata=torch.empty(0, 2),
        num_actual_tokens=10,
        num_decodes=1,
        num_decode_tokens=6,
        num_prefills=1,
        num_prefill_tokens=4,
        max_query_len=6,
        decode_query_len=6,
        max_seq_len=cursor + 6,
        storage_block_size=12,
        compress_ratio=1,
    )
    positions = logical[:, None] + torch.tensor([0, 10, 20])
    groups, anchors, valid = gather_verify_groups(
        rows, positions, meta, ring, pos, ratio
    )
    assert valid.all()
    for i in range(10):
        last = int(logical[i])
        if last % 4 == 3:
            torch.testing.assert_close(
                groups[i], truth[last - 3 : last + 1], rtol=0, atol=0
            )
            assert anchors[i].tolist() == [last - 3, last + 7, last + 17]


def _bundle():
    return {
        "text_config": {
            "hidden_size": 7168,
            "num_hidden_layers": 94,
            "vocab_size": 157184,
            "index_topk": 2048,
            "rope_theta": 20000000,
            "partial_rotary_factor": 0.5,
            "num_experts": 768,
            "layer_group_size": [1] * 94,
        },
        "dspark_config": {
            "architectures": ["LingV3ForCausalLMDSparkMLA"],
            "block_size": 5,
            "mask_token_id": 156894,
            "target_layer_ids": [91, 92, 93],
            "target_attn_input": True,
            "target_attn_input_strategy": "mixed",
            "markov_head_type": "vanilla",
            "num_target_layers": 94,
            "num_hidden_layers": 3,
            "num_experts": 128,
            "num_attention_heads": 96,
            "num_key_value_heads": 96,
            "q_lora_rank": 1536,
            "kv_lora_rank": 512,
            "qk_rope_head_dim": 64,
            "swa_window_size": 2048,
        },
    }


def test_draft_view(tmp_path):
    import json

    from examples.offline_inference.prepare_ling_dspark import prepare
    from vllm.transformers_utils.configs.k3_dspark import K3DSparkConfig

    src = tmp_path / "src"
    src.mkdir()
    (src / "config.json").write_text(json.dumps(_bundle()))
    weights = src / "draft_model.safetensors"
    weights.touch()
    out = tmp_path / "out"
    prepare(src, out)
    assert (out / "model.safetensors").samefile(weights)
    cfg = K3DSparkConfig.from_pretrained(out)
    assert cfg.target_depth == 94
    assert cfg.num_target_layers == cfg.num_hidden_layers == 3
    assert cfg.eagle_aux_hidden_state_layer_ids == [91, 92, 93]
    assert cfg.num_experts == 128
    assert cfg.is_causal is False and cfg.sample_from_anchor is True
    assert cfg.rope_parameters["rope_theta"] == 20000000
    assert not hasattr(cfg, "index_topk")


@pytest.mark.parametrize(
    "field,value",
    [
        ("target_layer_ids", [91, 92, 94]),
        ("target_attn_input", False),
        ("target_attn_input_strategy", "mean"),
        ("target_layer_ids", [91, 91, 93]),
    ],
)
def test_invalid_capture(field, value):
    from examples.offline_inference.prepare_ling_dspark import normalize

    bundle = _bundle()
    bundle["dspark_config"][field] = value
    with pytest.raises(ValueError, match="Incompatible Ling"):
        normalize(bundle)
