# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.models import bailing_mega_moe as ling
from vllm.models.common.ops import sequence_parallel as sp


@pytest.mark.parametrize("raise_in_kernel", [False, True])
def test_router_and_experts_use_local_mask(monkeypatch, raise_in_kernel):
    monkeypatch.setenv("VLLM_MOE_SKIP_PADDING", "1")
    monkeypatch.setattr(sp, "get_tensor_model_parallel_world_size", lambda: 2)
    monkeypatch.setattr(sp, "get_tensor_model_parallel_rank", lambda: 1)
    full = torch.zeros(5, 4)
    mask = torch.tensor([False, False, False, True, False, False])
    ctx = SimpleNamespace(is_padding=mask)
    monkeypatch.setattr(ling, "get_forward_context", lambda: ctx)
    monkeypatch.setattr(ling, "is_forward_context_available", lambda: True)
    local = sp.sp_shard(full)
    expected = torch.tensor([True, False, True])

    def select_experts(x, logits, dtype):
        torch.testing.assert_close(ctx.is_padding, expected)
        return torch.ones(3, 1), torch.zeros(3, 1, dtype=dtype)

    def experts(x, weights, ids):
        torch.testing.assert_close(ctx.is_padding, expected)
        if raise_in_kernel:
            raise RuntimeError("test failure")
        return x

    layer = SimpleNamespace(
        router=SimpleNamespace(select_experts=select_experts), routed_experts=experts
    )
    if raise_in_kernel:
        with pytest.raises(RuntimeError, match="test failure"):
            ling.BailingMegaMoE.forward(layer, local, torch.zeros(3, 2), full)
    else:
        result = ling.BailingMegaMoE.forward(layer, local, torch.zeros(3, 2), full)
        torch.testing.assert_close(result, local)
    assert ctx.is_padding is mask


@pytest.mark.parametrize("cross_dp", [False, True])
def test_empty_attention_group_serves_only_cross_dp_peers(cross_dp):
    calls = []

    def run_experts(x, weights, ids):
        assert x.shape == (0, 4) and x.dtype == torch.bfloat16
        assert weights.shape == ids.shape == (0, 2)
        assert weights.dtype == torch.float32 and ids.dtype == torch.int32
        calls.append(True)

    run_experts.hidden_size = 4
    run_experts.top_k = 2
    layer = SimpleNamespace(cross_dp=cross_dp, routed_experts=run_experts)
    ling.BailingMegaMoE.serve_peers(layer, torch.empty(0, 8, dtype=torch.bfloat16))
    assert len(calls) == int(cross_dp)
