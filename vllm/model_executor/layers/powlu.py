# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from functools import cache

import torch

from vllm.triton_utils import tl, triton


@cache
def bf16_powlu_table(device: torch.device, m: float) -> torch.Tensor:
    from vllm.model_executor.layers.activation import powlu_and_mul

    # BF16 has 65536 gate bit patterns. Keep the eager gate result in FP32
    # so multiplication by up is followed by exactly one BF16 rounding.
    gates = torch.arange(65536, device=device, dtype=torch.int32)
    gates = gates.to(torch.int16).view(torch.bfloat16).float()
    inputs = torch.stack((gates, torch.ones_like(gates)), dim=-1)
    return powlu_and_mul(inputs, m).flatten()


@triton.jit
def bf16_powlu_mul(gate, up, table):
    bits = gate.to(tl.uint16, bitcast=True).to(tl.int32)
    return tl.load(table + bits) * up.to(tl.float32)


@triton.jit
def _powlu_mul_kernel(x, out, table, size, width: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    gate_offsets = offsets + (offsets // width) * width
    gate = tl.load(x + gate_offsets, offsets < size, other=0.0)
    up = tl.load(x + gate_offsets + width, offsets < size, other=0.0)
    tl.store(out + offsets, bf16_powlu_mul(gate, up, table), offsets < size)


def powlu_mul_out(x: torch.Tensor, out: torch.Tensor, m: float) -> torch.Tensor:
    if out.numel():
        block = 256
        _powlu_mul_kernel[(triton.cdiv(out.numel(), block),)](
            x, out, bf16_powlu_table(x.device, m), out.numel(), out.shape[-1], block
        )
    return out


@triton.jit
def _powlu_mxfp8_kernel(
    x, table, out, sf, rows, width: tl.constexpr, GROUPS: tl.constexpr
):
    row = tl.program_id(0)
    group = tl.program_id(1) * GROUPS + tl.arange(0, GROUPS)
    col = group[:, None] * 32 + tl.arange(0, 32)[None, :]
    valid = (row < rows) & (col < width)
    base = row.to(tl.int64) * 2 * width + col
    gate = tl.load(x + base, valid, other=0.0)
    up = tl.load(x + base + width, valid, other=0.0)
    y = bf16_powlu_mul(gate, up, table).to(tl.bfloat16).to(tl.float32)
    # Match the FlashInfer CuTe quantizer's upward-rounded E8M0 exponent.
    amax = tl.max(tl.abs(y), axis=1) * (1.0 / 448.0)
    bits = amax.to(tl.uint32, bitcast=True)
    exponent = bits >> 23
    mantissa = bits & 0x7FFFFF
    bump = (mantissa != 0) & ((exponent != 0) | (mantissa > 0x400000))
    scale = tl.minimum(exponent + bump.to(tl.uint32), 254)
    inv = tl.where(scale == 0, 0, (254 - scale) << 23).to(tl.float32, bitcast=True)
    tl.store(
        out + row.to(tl.int64) * width + col,
        (y * inv[:, None]).to(tl.float8e4nv),
        valid,
    )
    # F8_128x4: [row tile, group tile, row % 32, row // 32 % 4, group % 4].
    padded_groups: tl.constexpr = tl.cdiv(width // 32, 4) * 4
    index = (
        (row // 128) * padded_groups * 128
        + (group // 4) * 512
        + (row % 32) * 16
        + (row // 32 % 4) * 4
        + group % 4
    )
    tl.store(
        sf + index,
        tl.where((row < rows) & (group < width // 32), scale, 0),
        group < padded_groups,
    )


def powlu_mxfp8_quant(x: torch.Tensor, m: float):
    """Return the BF16-rounded PowLU result in FlashInfer's swizzled MXFP8 layout."""
    from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
    from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic

    rows, twice_width = x.shape
    width = twice_width // 2
    padded_rows = triton.cdiv(rows, 128) * 128
    padded_groups = triton.cdiv(width, 128) * 4
    out = x.new_empty((rows, width), dtype=torch.float8_e4m3fn)
    scales = x.new_empty((padded_rows * padded_groups,), dtype=torch.uint8)
    if rows:
        _powlu_mxfp8_kernel[(padded_rows, triton.cdiv(padded_groups, 8))](
            x, bf16_powlu_table(x.device, m), out, scales, rows, width, 8
        )
    return QuantizedActivation(out, scales, x.dtype, out.shape, kMxfp8Dynamic)
