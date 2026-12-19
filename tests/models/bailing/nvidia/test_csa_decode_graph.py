# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Replay real Ling CSA with mutable metadata and byte-exact cache checks."""

from dataclasses import replace
from pathlib import Path

import pytest
import torch

from vllm.config import (
    CacheConfig,
    DeviceConfig,
    KernelConfig,
    ModelConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.distributed import (
    destroy_distributed_environment,
    destroy_model_parallel,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm.forward_context import set_forward_context
from vllm.models.bailing_v3.nvidia.ops.csa import (
    LingCSAIndexer,
    LingCSAIndexerMetadataBuilder,
)
from vllm.transformers_utils.configs.bailing_moe_v3_vl import BailingMoeV3VLConfig
from vllm.utils.torch_utils import set_default_torch_dtype
from vllm.v1.attention.backend import CommonAttentionMetadata


@pytest.mark.parametrize("group_size", [128, 32])
def test_csa_decode_graph_updates_lengths_pages_and_slots(tmp_path, group_size):
    folder = str(tmp_path)
    root = Path(folder)
    cfg = BailingMoeV3VLConfig(
        text_config={
            "num_hidden_layers": 0,
            "layer_group_size": [],
            "hidden_size": 16,
            "vocab_size": 32,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "qk_nope_head_dim": 128,
            "qk_rope_head_dim": 64,
            "kv_lora_rank": 8,
            "q_lora_rank": 8,
            "v_head_dim": 8,
            "max_position_embeddings": 192,
            "pad_token_id": 0,
            "eos_token_id": 1,
            "index_head_dim": 128,
            "index_quant_group_size": group_size,
            "index_n_heads": 8,
            "index_topk": 8,
            "index_compress_ratio": 4,
            "index_weighted_pooling": True,
            "index_k_norm_type": "LayerNorm",
            "index_k_norm_eps": 1e-6,
            "indexer_rope_interleave": True,
        },
        mrope_section=[8, 12, 12],
    )
    cfg.save_pretrained(root / "config")
    mc = ModelConfig(
        model=str(root / "config"),
        dtype="bfloat16",
        skip_tokenizer_init=True,
        enforce_eager=True,
        max_model_len=192,
    )
    vc = VllmConfig(
        model_config=mc,
        device_config=DeviceConfig("cuda"),
        cache_config=CacheConfig(block_size=64, enable_prefix_caching=False),
        kernel_config=KernelConfig(linear_backend="marlin", moe_backend="marlin"),
    )
    with (
        set_current_vllm_config(vc),
        set_default_torch_dtype(torch.bfloat16),
        torch.device("cuda"),
        torch.inference_mode(),
    ):
        init_distributed_environment(
            world_size=1,
            rank=0,
            local_rank=0,
            distributed_init_method=f"file://{root}/dist",
            backend="nccl",
        )
        initialize_model_parallel(1, 1, backend="nccl")
        try:
            indexer = LingCSAIndexer(
                vc,
                cfg.text_config,
                torch.empty((128, 128), dtype=torch.int32),
                "model.layers.0.self_attn.indexer",
                None,
            )
            for param in indexer.parameters():
                param.zero_()
            indexer.k_norm.weight.fill_(1)
            indexer.wk.weight[:16].copy_(torch.eye(16, dtype=torch.bfloat16))
            owners = [indexer.raw_key_cache, indexer.compressed_key_cache]
            storage = []
            builders = []
            for owner in owners:
                spec = owner.get_kv_cache_config(vc).spec
                backing = torch.full(
                    (7, 2, 1, spec.num_states, owner.head_size), 7, dtype=spec.dtype
                )
                owner.bind_kv_cache(backing[:, 1])
                storage.append(backing)
                builders.append(
                    LingCSAIndexerMetadataBuilder(
                        spec, [owner.prefix], vc, torch.device("cuda")
                    )
                )
            from vllm.config import CUDAGraphMode

            torch.manual_seed(42)
            for param in indexer.parameters():
                param.copy_(torch.randn_like(param.float()).to(param.dtype) * 0.05)
            indexer.k_norm.weight.fill_(1)
            indexer.k_norm.bias.zero_()
            indexer.weights_proj.weight.zero_()
            indexer.weights_proj.weight[:, 0].fill_(1)
            # Stable graph inputs; metadata builders update their own GPU buffers.
            x = torch.zeros(2, 16, dtype=torch.bfloat16)
            qr = torch.zeros(2, 8, dtype=torch.bfloat16)
            pos = torch.zeros(3, 2, dtype=torch.int64)
            tables = [torch.zeros((2, 3), dtype=torch.int32) for _ in owners]

            def metadata(lengths, active, size=1):
                starts = torch.arange(3, dtype=torch.int32) * size
                common = CommonAttentionMetadata(
                    num_actual_tokens=2 * size,
                    num_reqs=2,
                    max_query_len=size,
                    query_start_loc=starts,
                    query_start_loc_cpu=starts.cpu(),
                    max_seq_len=max(lengths),
                    seq_lens=torch.tensor(lengths, dtype=torch.int32),
                    seq_lens_cpu_upper_bound=torch.tensor(
                        lengths, dtype=torch.int32, device="cpu"
                    ),
                    block_table_tensor=tables[0],
                    slot_mapping=torch.tensor(
                        [10 if active[0] else -1] * size
                        + [20 if active[1] else -1] * size,
                        dtype=torch.int64,
                    ),
                )
                return {
                    o.prefix: b.build(0, replace(common, block_table_tensor=t))
                    for o, b, t in zip(owners, builders, tables)
                }

            # A chunk crosses the first group boundary. The padding request
            # has a stale compressed page but no live raw ring.
            tables[0][0, 0] = 1
            tables[1][:, 0] = torch.tensor([2, 3])
            before = [v.clone() for v in storage]
            indexer.topk_indices_buffer.fill_(77)
            for start, size in ((0, 3), (3, 4)):
                end = start + size
                md = metadata([end, end], [True, False], size)
                coords = torch.arange(start, end).repeat(2)
                coords = torch.stack((coords, -coords, 2 * coords))
                with set_forward_context(md, vc, num_tokens=2 * size):
                    ids = indexer(
                        torch.ones(2 * size, 16), torch.ones(2 * size, 8), coords
                    )
                assert (ids[size : 2 * size] == -1).all()
                assert (ids[2 * size :] == 77).all()
                for row in range(size):
                    length = start + row + 1
                    assert torch.equal(ids[row, :length], torch.arange(length))
                    assert (ids[row, length:] == -1).all()
            assert torch.equal(
                owners[0].rope_position_cache[1, :3, 0],
                torch.tensor([[4, -4, 8], [5, -5, 10], [6, -6, 12]]),
            )
            assert not torch.equal(storage[1][2], before[1][2])
            assert torch.equal(storage[1][3], before[1][3])
            for dst, src in zip(storage, before):
                assert torch.equal(dst[0], src[0])
                dst.copy_(src)
            for table in tables:
                table.zero_()

            indexer.topk_indices_buffer[2:].fill_(77)
            md = metadata([1, 1], [False, False])
            with set_forward_context(
                md, vc, num_tokens=2, cudagraph_runtime_mode=CUDAGraphMode.FULL
            ):
                for _ in range(3):
                    indexer(x, qr, pos)
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    result = indexer(x, qr, pos)
            print("Captured full device-only CSA decode graph", flush=True)
            lengths = [0, 0]
            for step in range(130):
                active = [True, step >= 5 and not 40 <= step < 50]
                if step == 67:
                    lengths[0] = 0
                for i in range(2):
                    if active[i]:
                        lengths[i] += 1
                tables[0].zero_()
                tables[0][:, 0] = torch.tensor([1, 2 if active[1] else 0])
                tables[1][0] = torch.tensor([1, 2, 3] if step < 67 else [3, 2, 1])
                tables[1][1] = torch.tensor([4, 5, 6])
                x.copy_(torch.randn_like(x))
                x[:, 0].abs_().add_(1)
                qr.copy_(torch.randn_like(qr))
                pos[0] = torch.tensor(lengths) - 1
                pos[1] = torch.tensor(lengths) * -2
                pos[2] = torch.tensor(lengths) * 3 - 20
                md = metadata([max(1, n) for n in lengths], active)
                before = [v.clone() for v in storage]
                with set_forward_context(md, vc, num_tokens=2):
                    expected = indexer.forward_reference(x, qr, pos).clone()
                expected_state = [v.clone() for v in storage]
                for dst, src in zip(storage, before):
                    dst.copy_(src)
                with set_forward_context(
                    md, vc, num_tokens=2, cudagraph_runtime_mode=CUDAGraphMode.FULL
                ):
                    graph.replay()
                torch.cuda.synchronize()
                assert (result[2:] == 77).all()
                for row in range(2):
                    want = sorted(expected[row][expected[row] >= 0].tolist())
                    got = sorted(result[row][result[row] >= 0].tolist())
                    assert got == want, (step, row, got, want)
                for actual, reference in zip(storage, expected_state):
                    # Packed int64 coordinates can look like BF16 NaNs.
                    torch.testing.assert_close(
                        actual.view(torch.uint8),
                        reference.view(torch.uint8),
                        rtol=0,
                        atol=0,
                    )
                if step % 32 == 0:
                    print("decode replay matched reference at step", step, flush=True)
            print(
                "130 graph replays matched reference across padding, "
                "signed anchors, page transitions and slot reuse",
                flush=True,
            )
        finally:
            destroy_model_parallel()
            destroy_distributed_environment()


@torch.inference_mode()
def test_csa_and_attnres_replay_with_new_inputs():
    from vllm.models.bailing_v3.nvidia.ops.attn_res import BailingAttentionResidual
    from vllm.models.bailing_v3.nvidia.ops.csa import csa_select_tokens

    with torch.device("cuda"):
        layer = BailingAttentionResidual(128, 1e-6).bfloat16()
        bank = torch.randn(2, 3, 128).bfloat16()
        prefix = torch.randn(2, 128).bfloat16()
        scores = torch.zeros(2, 520)
        lengths = torch.tensor([13, 2073], dtype=torch.int32)

        def forward():
            return layer(prefix, bank, 3), csa_select_tokens(scores, lengths, 4, 2048)

        forward()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            mix, indices = forward()
        prefix.neg_()
        bank.mul_(0.5)
        scores[:, 512:] = 2.0
        lengths.copy_(torch.tensor([2073, 5], dtype=torch.int32))
        expect_mix, expect_indices = forward()
        graph.replay()

        torch.testing.assert_close(mix, expect_mix, atol=0, rtol=0)
        assert torch.equal(indices, expect_indices)
        chosen = indices[0, indices[0] >= 0]
        assert chosen.unique().numel() == chosen.numel()
        assert torch.all(chosen[1:] > chosen[:-1])
        assert chosen[-1].item() == 2072
        assert indices[1, :5].tolist() == list(range(5))
        assert torch.all(indices[1, 5:] == -1)


def test_group32_hadamard_scales_match_reference():
    from vllm.models.bailing_v3.nvidia.ops.csa import _hadamard, pack_csa_scales
    from vllm.models.bailing_v3.nvidia.ops.csa_decode import hadamard_quant_128

    torch.manual_seed(42)
    # Constant and alternating rows concentrate energy in separate groups.
    x = torch.randn(7, 32, 128, device="cuda", dtype=torch.bfloat16)
    x[0].zero_()
    x[1].fill_(1)
    x[2, :, 32:64].fill_(200)
    rotated = _hadamard(x).float().unflatten(-1, (4, 32))
    scale = (rotated.abs().amax(-1).clamp_min(1e-4) / 448).log2().ceil().exp2()
    expected = (rotated / scale.unsqueeze(-1)).flatten(-2).to(torch.float8_e4m3fn)
    values, words = hadamard_quant_128(x, group32=True)
    assert torch.equal(words, pack_csa_scales(scale))
    assert torch.equal(values.view(torch.uint8), expected.view(torch.uint8))


def test_group32_paged_scores_and_selection():
    from types import SimpleNamespace

    from vllm.models.bailing_v3.nvidia.ops.csa import (
        csa_block_scores,
        csa_select_tokens,
        pack_csa_scales,
        store_csa_index_keys,
    )
    from vllm.models.bailing_v3.nvidia.ops.csa_decode import (
        score_decode_keys,
        select_decode_indices,
    )

    # Use exact integer-valued dots to isolate group boundaries and page
    # addressing from floating-point reduction order. Row 3 is padding.
    torch.manual_seed(7)
    with torch.device("cuda"):
        lengths = torch.tensor([2053, 8194, 32771, 0])
        valid = lengths > 0
        raw = SimpleNamespace(
            logical_positions=lengths - 1,
            token_to_req=torch.arange(4, dtype=torch.int32),
        )
        table = (torch.randperm(3 * 128, dtype=torch.int32) + 1).reshape(3, 128)
        meta = SimpleNamespace(block_table=table, storage_block_size=64)
        cache = torch.zeros(385, 2, 64, 1, 132, dtype=torch.uint8)[:, 1]
        k = torch.randint(-2, 3, (3 * 8192, 128)).float()
        scales = 2.0 ** torch.randint(-2, 3, (3 * 8192, 4))
        slots = table.flatten()[:, None] * 64 + torch.arange(64)
        store_csa_index_keys(
            cache, slots.flatten(), k.to(torch.float8_e4m3fn), pack_csa_scales(scales)
        )
        q = torch.randint(-2, 3, (4, 32, 128)).bfloat16()
        weights = torch.randint(-2, 3, (4, 32)).float()
        scores = score_decode_keys(
            q, weights, cache, raw, meta, valid, 4, 8192, group32=True
        )
        out = torch.full((4, 2176), -1, dtype=torch.int32)
        select_decode_indices(scores, raw.logical_positions, valid, out, 4, 2048)
        restored = (k.unflatten(-1, (4, 32)) * scales.unsqueeze(-1)).reshape(
            3, 8192, 128
        )
        for i, n in enumerate((513, 2048, 8192)):
            expected = csa_block_scores(
                q[i : i + 1], restored[i, :n], weights[i : i + 1]
            )
            torch.testing.assert_close(scores[i, :n], expected[0], atol=0, rtol=0)
            ids = csa_select_tokens(expected, lengths[i : i + 1], 4, 2048)
            assert torch.equal(out[i, :2051], ids[0])
        assert (out[3] == -1).all()
