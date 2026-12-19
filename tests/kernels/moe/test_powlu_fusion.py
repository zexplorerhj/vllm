# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from unittest.mock import patch

import pytest
import torch

from vllm.model_executor.layers import powlu
from vllm.model_executor.layers.activation import powlu_and_mul
from vllm.model_executor.layers.fused_moe.activation import (
    ApplyMoEActivationConfig,
    MoEActivation,
    apply_moe_activation,
)
from vllm.model_executor.layers.quantization.utils.fp8_utils import (
    gated_mul_quant_fp8_packed_triton,
    per_token_group_quant_fp8_packed_for_deepgemm,
)
from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA kernels")


@pytest.mark.parametrize("width", [640, 5120])
def test_powlu_bf16_output(width):
    torch.manual_seed(42)
    x = torch.randn(19, width * 2, device="cuda", dtype=torch.bfloat16)
    out = torch.empty_like(x[:, :width]).contiguous()
    with patch.object(powlu, "powlu_mul_out", wraps=powlu.powlu_mul_out) as kernel:
        result = apply_moe_activation(
            MoEActivation.POWLU,
            out,
            x,
            activation_config=ApplyMoEActivationConfig(power_adaptive_m=3.5),
        )
        kernel.assert_called_once_with(x, out, 3.5)
    assert result is out
    torch.testing.assert_close(out, powlu_and_mul(x, 3.5), rtol=0, atol=0)


@pytest.mark.parametrize("width", [640, 5120])
def test_powlu_packed_quant_replay(width):
    torch.manual_seed(42)
    x = torch.randn(384, width * 2, device="cuda", dtype=torch.bfloat16)
    ends = torch.tensor([0, 2, 131], device="cuda", dtype=torch.int32)
    q = torch.empty((384, width), device="cuda", dtype=torch.float8_e4m3fn)
    args = dict(output_q=q, expert_ends=ends, expert_alignment=128, powlu_m=3.5)
    gated_mul_quant_fp8_packed_triton(x, **args)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _, scales = gated_mul_quant_fp8_packed_triton(x, **args)

    ref_q, ref_scales = per_token_group_quant_fp8_packed_for_deepgemm(
        powlu_and_mul(x, 3.5), 128, use_ue8m0=True
    )
    for counts in ([0, 2, 3], [1, 0, 9], [0, 0, 0]):
        start = 0
        offsets = []
        live = torch.zeros(384, device="cuda", dtype=torch.bool)
        for count in counts:
            live[start : start + count] = True
            offsets.append(start + count)
            start += ((count + 127) // 128) * 128
        ends.copy_(torch.tensor(offsets, device="cuda", dtype=torch.int32))
        q.view(torch.uint8).fill_(91)
        graph.replay()
        assert torch.equal(q.view(torch.uint8)[live], ref_q.view(torch.uint8)[live])
        assert torch.equal(scales[live], ref_scales[live])
        assert torch.all(q.view(torch.uint8)[~live] == 91)


@pytest.mark.skipif(
    not current_platform.is_device_capability_family(100),
    reason="FlashInfer CuTe-DSL MXFP8 on SM100/SM103",
)
@pytest.mark.parametrize("rows,width", [(8, 320), (64, 3072), (129, 160), (512, 320)])
def test_shared_dense_powlu_mxfp8_graph(rows, width):
    from vllm.model_executor.layers.powlu import powlu_mxfp8_quant
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        mxfp8_e4m3_quantize,
    )

    torch.manual_seed(42)
    x = torch.randn(rows, 2 * width, device="cuda", dtype=torch.bfloat16)
    powlu_mxfp8_quant(x, 3.5)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = powlu_mxfp8_quant(x, 3.5)
    for factor in (1.0, 1e-20, 0.0):
        x[:, width:].mul_(factor)
        q, sf = mxfp8_e4m3_quantize(powlu_and_mul(x, 3.5), is_sf_swizzled_layout=True)
        graph.replay()
        assert torch.equal(q.view(torch.uint8), result.data.view(torch.uint8))
        assert torch.equal(sf.reshape(-1), result.scale)


@torch.inference_mode()
def test_bailing_latent_moe_powlu(dist_init, workspace_init):
    """The two routed experts see the latent; the shared expert sees x[-1]."""
    from vllm.config import KernelConfig, VllmConfig, set_current_vllm_config
    from vllm.forward_context import set_forward_context
    from vllm.model_executor.models.bailing_moe_v3 import BailingMoeV3MoE
    from vllm.transformers_utils.configs.bailing_moe_v3_vl import BailingMoeV3TextConfig
    from vllm.utils.torch_utils import set_default_torch_dtype

    cfg = BailingMoeV3TextConfig(
        hidden_size=512,
        num_experts=4,
        num_experts_per_tok=2,
        num_shared_experts=1,
        moe_intermediate_size=128,
        moe_shared_expert_intermediate_size=128,
        n_group=1,
        topk_group=1,
        use_latent_moe=True,
        latent_moe_scale_factor=4,
        routed_scaling_factor=2.0,
        use_power_adaptive_activation=True,
        power_adaptive_m=3.5,
    )
    vc = VllmConfig(kernel_config=KernelConfig(moe_backend="triton"))
    with (
        set_current_vllm_config(vc),
        torch.device("cuda"),
        set_default_torch_dtype(torch.bfloat16),
    ):
        layer = BailingMoeV3MoE(cfg, prefix="model.layers.0.mlp")
        for param in layer.parameters():
            param.zero_()
        layer.latent_down_proj.weight[:2, :2].copy_(torch.eye(2))
        layer.latent_up_proj.weight[2, 0] = 1
        # Equal logits and positive bias on experts 0/1 give each weight 1.
        layer.gate.expert_bias[:2].fill_(1)
        experts = layer.experts.routed_experts
        experts.w13_weight[:2, 0, 0] = 1
        experts.w13_weight[:2, 128, 1] = 1
        experts.w2_weight[:2, 0, 0] = 1
        shared = layer.shared_experts
        shared.gate_up_proj.weight[0, 0] = 1
        shared.gate_up_proj.weight[128, -1] = 1
        shared.down_proj.weight[3, 0] = 1
        experts.quant_method.process_weights_after_loading(experts)
        layer.experts.process_weights_after_loading()

        # A unit gate would hide both a wrong exponent and a SiLU fallback.
        x = torch.zeros(6, 512)
        x[:, 0] = torch.tensor([-4, -1, 0, 0.25, 4, 9])
        x[:, 1] = torch.tensor([1, 2, 4, 1, 2, 4])
        x[:, -1] = torch.tensor([2, 1, 8, 2, 1, 8])
        expected = torch.zeros_like(x)
        expected[:, 2:3] = 2 * powlu_and_mul(x[:, :2], 3.5)
        expected[:, 3:4] = powlu_and_mul(x[:, [0, -1]], 3.5)
        with set_forward_context(None, vc):
            actual = layer(x)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
