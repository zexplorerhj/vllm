# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused sigmoid-gate-multiply Triton kernel: `out = x * sigmoid(gate)`."""

import torch

from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kFp8Dynamic128Sym,
    kFp8StaticTensorSym,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

_QUANT = {None: "none", kFp8StaticTensorSym: "fp8", kFp8Dynamic128Sym: "fp8_group128"}


@triton.jit
def _fused_sigmoid_gate_mul_kernel(
    x_ptr,
    gate_ptr,
    out_ptr,
    scale_ptr,
    hidden,
    x_stride_t,
    gate_stride_t,
    out_stride_t,
    BLOCK: tl.constexpr,
    QUANT: tl.constexpr,
    GATE_GROUP_SIZE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < hidden

    x = tl.load(x_ptr + row * x_stride_t + offs, mask=mask, other=0.0)
    g = tl.load(
        gate_ptr + row * gate_stride_t + offs // GATE_GROUP_SIZE,
        mask=mask,
        other=0.0,
    )
    out = x.to(tl.float32) * tl.sigmoid(g.to(tl.float32))
    if QUANT != "none":
        out = out.to(x_ptr.dtype.element_ty).to(tl.float32)
    if QUANT == "fp8":
        out = tl.clamp(out * tl.math.div_rn(1.0, tl.load(scale_ptr)), -448.0, 448.0)
    elif QUANT == "fp8_group128":
        out = out.reshape(BLOCK // 128, 128)
        scale = tl.math.div_rn(tl.maximum(tl.max(tl.abs(out), 1), 1e-10), 448.0)
        groups = tl.program_id(1) * (BLOCK // 128) + tl.arange(0, BLOCK // 128)
        tl.store(
            scale_ptr + groups * tl.num_programs(0) + row,
            scale,
            mask=groups * 128 < hidden,
        )
        out = tl.clamp((out * tl.math.div_rn(1.0, scale[:, None])).reshape(BLOCK), -448.0, 448.0)
    tl.store(out_ptr + row * out_stride_t + offs, out.to(out_ptr.dtype.element_ty), mask=mask)


def fused_sigmoid_gate_mul(
    x: torch.Tensor,
    gate: torch.Tensor,
    scale: torch.Tensor | None = None,
    key: QuantKey | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Compute `x * sigmoid(gate)` in a single Triton kernel.

    Gate values can be shared by adjacent feature groups. The group size is
    inferred from the last dimensions of ``x`` and ``gate``.
    """
    quant = _QUANT[key]
    assert (scale is not None) == (quant == "fp8")
    if quant == "fp8_group128":
        assert x.ndim == 2 and x.shape[-1] % 128 == 0

    gate_group_size = 1
    if x.ndim == gate.ndim == 2 and 0 < gate.size(1) < x.size(1):
        gate_group_size, remainder = divmod(x.size(1), gate.size(1))
        if remainder:
            raise ValueError("gate width must evenly divide the hidden size")

    if (
        x.ndim != 2
        or gate.ndim != 2
        or x.size(0) != gate.size(0)
        or x.size(1) != gate.size(1) * gate_group_size
        or x.dtype != gate.dtype
        or not x.is_contiguous()
        or gate.stride(-1) != 1
        or (key is not None and not gate.is_contiguous())
        or not x.is_cuda
        or x.device != gate.device
        or (key is not None and not current_platform.is_cuda())
    ):
        g = gate.float().sigmoid()
        if gate_group_size == 1:
            out = x * g
        else:
            out = (
                x.unflatten(-1, (gate.shape[-1], gate_group_size)) * g.unsqueeze(-1)
            ).flatten(-2)
        if quant == "fp8_group128":
            from vllm.model_executor.layers.quantization.utils.fp8_utils import (
                per_token_group_quant_fp8,
            )

            return per_token_group_quant_fp8(
                out.to(x.dtype), 128, column_major_scales=True, use_ue8m0=False
            )
        if quant == "none":
            return out.to(x.dtype), None
        from vllm import _custom_ops as ops

        return ops.scaled_fp8_quant(out, scale, group_shape=(-1, -1))

    num_tokens, hidden = x.shape
    out = torch.empty_like(x, dtype=x.dtype if quant == "none" else torch.float8_e4m3fn)
    if quant == "fp8_group128":
        scale = torch.empty(
            (hidden // 128, num_tokens), dtype=torch.float32, device=x.device
        ).t()
    if num_tokens == 0 or hidden == 0:
        return out, scale

    if quant == "fp8_group128":
        block = 128 if num_tokens < 32 else 1024
        num_warps = 4
    elif hidden <= 1024:
        block = triton.next_power_of_2(hidden)
        num_warps = 4
    elif hidden <= 4096:
        block = 1024
        num_warps = 4
    else:
        block = 2048
        num_warps = 8

    grid = (num_tokens, triton.cdiv(hidden, block))
    _fused_sigmoid_gate_mul_kernel[grid](
        x,
        gate,
        out,
        scale if scale is not None else x,
        hidden,
        x.stride(0),
        gate.stride(0),
        out.stride(0),
        BLOCK=block,
        QUANT=quant,
        GATE_GROUP_SIZE=gate_group_size,
        num_warps=num_warps,
    )
    return out, scale
