# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FP32 depth mixing for Ling's non-split attention residuals."""

import torch
from torch import nn

from vllm.triton_utils import tl, triton


@triton.jit
def _add_score_stats(a_sq, a_dot, b_sq, b_dot):
    return a_sq + b_sq, a_dot + b_dot


@triton.jit
def _score(
    prefix,
    bank,
    norm,
    proj,
    scores,
    eps,
    prefix_stride,
    bank_stride,
    row_stride,
    H: tl.constexpr,
    ROWS: tl.constexpr,
    SCORE_WIDTH: tl.constexpr,
    TILE: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    row = tl.program_id(1)
    base = tl.where(
        row == ROWS,
        prefix + token * prefix_stride,
        bank + token * bank_stride + row * row_stride,
    )
    channel = tl.arange(0, TILE)
    value = tl.load(base + channel, channel < H, other=0.0).to(tl.float32)
    gamma = tl.load(norm + channel, channel < H, other=0.0).to(tl.float32)
    query = tl.load(proj + channel, channel < H, other=0.0).to(tl.float32)
    squared, dot = tl.reduce(
        (value * value, value * (gamma * query)), 0, _add_score_stats
    )
    score = dot * (1.0 / tl.sqrt(squared / H + eps))
    tl.store(scores + token * SCORE_WIDTH + row, score)


@triton.jit
def _mix(
    prefix,
    bank,
    scores,
    output,
    prefix_stride,
    bank_stride,
    row_stride,
    H: tl.constexpr,
    ROWS: tl.constexpr,
    SCORE_WIDTH: tl.constexpr,
    TILE: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    channel = tl.program_id(1) * TILE + tl.arange(0, TILE)
    rows = tl.arange(0, SCORE_WIDTH)
    logits = tl.load(
        scores + token * SCORE_WIDTH + rows, rows <= ROWS, other=-float("inf")
    )
    weights = tl.exp(logits - tl.max(logits, 0))
    weights /= tl.sum(weights, 0)
    mixed = tl.full((TILE,), 0.0, tl.float32)
    for row in tl.static_range(ROWS + 1):
        if row == ROWS:
            ptr = prefix + token * prefix_stride
        else:
            ptr = bank + token * bank_stride + row * row_stride
        x = tl.load(ptr + channel, channel < H, other=0.0).to(tl.float32)
        p = tl.sum(tl.gather(weights, tl.full((1,), row, tl.int32), 0), 0)
        mixed = tl.fma(p, x, mixed)
    tl.store(output + token * H + channel, mixed, channel < H)


def mix_depth_rows(prefix, bank, valid_rows, norm_weight, proj_weight, eps):
    tokens, hidden = prefix.shape
    width = triton.next_power_of_2(valid_rows + 1)
    scores = torch.empty((tokens, width), device=prefix.device, dtype=torch.float32)
    result = torch.empty((tokens, hidden), device=prefix.device, dtype=prefix.dtype)
    strides = (prefix.stride(0), bank.stride(0), bank.stride(1))
    _score[(tokens, valid_rows + 1)](
        prefix,
        bank,
        norm_weight,
        proj_weight,
        scores,
        eps,
        *strides,
        hidden,
        valid_rows,
        width,
        triton.next_power_of_2(hidden),
        num_warps=8,
    )
    _mix[(tokens, triton.cdiv(hidden, 1024))](
        prefix,
        bank,
        scores,
        result,
        *strides,
        hidden,
        valid_rows,
        width,
        1024,
        num_warps=4,
    )
    return result


def residual_write_interval(block_size: int) -> int:
    if block_size < 2:
        raise ValueError("attention_residual_block_size must be at least 2")
    return block_size // 2


class BailingResidualNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        values = x.float()
        normalized = values * torch.rsqrt(
            values.square().mean(-1, keepdim=True) + self.eps
        )
        return (normalized * self.weight.float()).to(x.dtype)


class BailingAttentionResidual(nn.Module):
    """Score frozen depth blocks and the current prefix for each token."""

    def __init__(self, hidden_size: int, eps: float):
        super().__init__()
        self.res_norm = BailingResidualNorm(hidden_size, eps)
        self.res_proj = nn.Linear(hidden_size, 1, bias=False)

    def forward(
        self, prefix: torch.Tensor, bank: torch.Tensor, valid_rows: int
    ) -> torch.Tensor:
        if valid_rows == 0:
            return prefix
        if (
            prefix.is_cuda
            and prefix.shape[0] > 0
            and prefix.shape[-1] <= 8192
            and prefix.stride(-1) == bank.stride(-1) == 1
            and valid_rows < 16
        ):
            # Kimi's native SM100 path interprets all four inputs as BF16.
            if (
                prefix.dtype
                == bank.dtype
                == self.res_norm.weight.dtype
                == self.res_proj.weight.dtype
                == torch.bfloat16
                and torch.version.hip is None
            ):
                from vllm.models.kimi_k3.nvidia.ops import attn_res

                return attn_res(
                    prefix=prefix,
                    delta=None,
                    blocks=bank,
                    norm_weight=self.res_norm.weight,
                    qk_weight=self.res_proj.weight.squeeze(0),
                    output_norm_weight=None,
                    num_blocks=valid_rows,
                    block_write_idx=-1,
                    eps=self.res_norm.eps,
                    output_norm_eps=0.0,
                )
            return mix_depth_rows(
                prefix,
                bank,
                valid_rows,
                self.res_norm.weight,
                self.res_proj.weight,
                self.res_norm.eps,
            )
        sources = torch.cat((bank[:, :valid_rows], prefix.unsqueeze(1)), dim=1)
        values = sources.float()
        score_weight = self.res_norm.weight.float() * self.res_proj.weight.float()
        logits = (values * score_weight).sum(-1) * torch.rsqrt(
            values.square().mean(-1) + self.res_norm.eps
        )
        return (
            (logits.softmax(dim=1).unsqueeze(-1) * values).sum(dim=1).to(prefix.dtype)
        )
