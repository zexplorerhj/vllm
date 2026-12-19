# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.models import bailing_moe_v3 as ling


@pytest.mark.parametrize("use_attn_res", [False, True])
def test_bailing_pp_boundary(monkeypatch, use_attn_res):
    hidden = torch.tensor([[2, -3], [5, 8]], dtype=torch.bfloat16)
    residual = torch.tensor([[0.25, 10], [-2, 4]], dtype=hidden.dtype)
    merged = hidden + residual
    positions = torch.arange(len(hidden))
    pp = SimpleNamespace(is_first_rank=True, is_last_rank=False)
    monkeypatch.setattr(ling, "get_pp_group", lambda: pp)

    def first_layer(x, positions, skip, bank):
        if use_attn_res:
            bank[:, 0].copy_(x)
        return x, residual

    def second_layer(x, positions, skip, bank):
        if use_attn_res:
            assert skip is None
            torch.testing.assert_close(x, merged, rtol=0, atol=0)
            torch.testing.assert_close(bank[:, 0], hidden, rtol=0, atol=0)
            bank[:, 1].copy_(x)
        else:
            torch.testing.assert_close(x, hidden, rtol=0, atol=0)
            torch.testing.assert_close(skip, residual, rtol=0, atol=0)
        return x, skip

    stage = SimpleNamespace(
        start_layer=0,
        end_layer=1,
        layers=[first_layer, second_layer],
        use_attention_residual=use_attn_res,
        input_bank_rows=0,
        residual_bank_rows=1,
    )
    forward = ling.BailingMoeV3Model.forward
    sent = forward(stage, None, positions, inputs_embeds=hidden)
    stage.start_layer, stage.end_layer = 1, 2
    stage.input_bank_rows, stage.residual_bank_rows = 1, 2
    wrapper = SimpleNamespace(model=stage, config=SimpleNamespace(hidden_size=2))
    make_buffers = ling.BailingMoeV3ForCausalLM.make_empty_intermediate_tensors
    received = make_buffers(wrapper, len(hidden) + 1, hidden.dtype, hidden.device)
    keys = {"hidden_states", "attn_res_bank" if use_attn_res else "residual"}
    assert sent.tensors.keys() == received.tensors.keys() == keys
    for key in keys:
        received[key][: len(hidden)].copy_(sent[key])
    pp.is_first_rank = False
    # Run a middle stage too, including forwarding an already-merged prefix.
    out = forward(stage, None, positions, received[: len(hidden)])
    assert out.tensors.keys() == keys
    torch.testing.assert_close(
        out["hidden_states"], merged if use_attn_res else hidden, rtol=0, atol=0
    )
