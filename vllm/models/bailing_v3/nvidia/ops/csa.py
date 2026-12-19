# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ling CSA bring-up path using QSA cache ownership and sparse MLA consumers.

Preserves the learned pooling and DSA head gates. Blackwell prefill uses bounded
MQA score tiles and device-side selection; single-token decode uses fixed-shape GPU
cache operations for full CUDA graph replay.
"""

import copy
from dataclasses import dataclass
from functools import cached_property

import torch
from torch import nn

from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.config import CUDAGraphMode
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.layernorm import LayerNorm, RMSNorm
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.layers.quantization.utils.fp8_utils import (
    per_token_group_quant_fp8,
)
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.models.qwen4_exp.common.qsa_indexer import (
    QSACompressedKeyCache,
    QSAIndexerBackend,
    QSAIndexerMetadata,
    QSAIndexerMetadataBuilder,
    QSARawKeyCache,
)
from vllm.platforms import current_platform
from vllm.utils.deep_gemm import is_deep_gemm_supported
from vllm.v1.attention.backend import AttentionCGSupport, CommonAttentionMetadata


def gather_verify_groups(packed, positions, metadata, ring, position_ring, ratio):
    """Gather groups from this step and its committed prefix before ring writes.

    QSA reserves a ring wider than the open group plus the proposal. After
    rejection, positions restart at the accepted length, so tentative rows
    are never read as history. Only the group-ending rows publish pooled keys.
    """
    n = packed.shape[0]
    device = packed.device
    logical = metadata.logical_positions[:n]
    req = metadata.token_to_req[:n]
    slots = metadata.block_table[:, 0].index_select(0, req.clamp_min(0)).long()
    valid = (req >= 0) & (logical >= 0) & (slots > 0)
    start = metadata.query_start_loc.index_select(0, req.clamp_min(0))
    first = torch.arange(n, device=device) - logical.remainder(ratio)
    anchor = logical - logical.remainder(ratio)
    offsets = torch.arange(ratio, device=device)
    rows = first[:, None] + offsets
    old = (anchor[:, None] + offsets).remainder(ring.shape[1])
    prior = ring[slots.clamp_min(0)[:, None], old]
    current = packed[rows.clamp(0, n - 1)]
    grouped = torch.where((rows < start[:, None]).unsqueeze(-1), prior, current)
    if position_ring is None:
        anchors = anchor[:, None]
    else:
        prior_pos = position_ring[slots.clamp_min(0), old[:, 0]]
        anchors = torch.where(
            (first < start)[:, None], prior_pos, positions[first.clamp_min(0)]
        )
    return grouped, anchors.masked_fill(~valid[:, None], 0), valid


def pool_csa_keys(
    keys: torch.Tensor, gates: torch.Tensor | None, position_bias: torch.Tensor | None
) -> torch.Tensor:
    """Pool `[blocks, ratio, channels]` before normalization and RoPE."""
    logits = (
        torch.zeros_like(keys, dtype=torch.float32) if gates is None else gates.float()
    )
    if position_bias is not None:
        logits = logits + position_bias.float()
    return (logits.softmax(dim=-2) * keys).sum(dim=-2).to(keys.dtype)


def csa_select_tokens(
    logits: torch.Tensor, visible_lengths: torch.Tensor, ratio: int, budget: int
) -> torch.Tensor:
    """Select complete causal blocks and append each query's incomplete tail."""
    if ratio < 2 or budget <= 0 or budget % ratio:
        raise ValueError("CSA requires ratio > 1 and a positive budget divisible by it")
    rows, blocks = logits.shape
    if blocks <= budget // ratio:
        tokens = torch.arange(budget + ratio - 1, device=logits.device)
        return torch.where(tokens[None, :] < visible_lengths[:, None], tokens, -1).int()
    block_ids = torch.arange(blocks, device=logits.device)
    visible = block_ids[None, :] < visible_lengths[:, None] // ratio
    k = budget // ratio
    # Match the FP32 radix key, including SGLang's ordering of +0 above -0.
    bits = logits.float().contiguous().view(torch.int32)
    keys = torch.where(bits < 0, bits ^ 0x7FFFFFFF, bits)
    masked = keys.masked_fill(~visible, torch.iinfo(torch.int32).min)
    # SGLang's fused Ling selector breaks threshold ties by logical block ID
    # and presents the winners to sparse MLA in original sequence order.
    selected = masked.argsort(dim=-1, descending=True, stable=True)[:, :k]
    selected = selected.masked_fill(~visible.gather(1, selected), blocks)
    selected = selected.sort(dim=-1).values
    selected = selected.masked_fill(selected == blocks, -1)
    members = torch.arange(ratio, device=logits.device)
    tokens = selected[:, :, None] * ratio + members
    tokens = tokens.masked_fill(selected[:, :, None] < 0, -1).flatten(1)
    offsets = torch.arange(ratio - 1, device=logits.device)
    tail = visible_lengths[:, None] // ratio * ratio + offsets
    tail = tail.masked_fill(offsets >= visible_lengths[:, None] % ratio, -1)
    result = torch.cat((tokens, tail), dim=-1)
    order = torch.arange(result.shape[1], device=logits.device).expand(rows, -1)
    order = torch.where(result >= 0, order, order + result.shape[1]).argsort(
        dim=-1, stable=True
    )
    return result.gather(1, order).to(torch.int32)


def csa_pool_chunk(
    pending: torch.Tensor,
    rows: torch.Tensor,
    ratio: int,
    weighted: bool,
    position_bias: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Complete raw key/gate groups without losing a chunk-straddling tail."""
    combined = torch.cat((pending, rows), dim=0)
    count = combined.shape[0] // ratio
    width = combined.shape[-1] // 2
    blocks = combined[: count * ratio].reshape(count, ratio, 2 * width)
    pooled = pool_csa_keys(
        blocks[..., :width], blocks[..., width:] if weighted else None, position_bias
    )
    return pooled, combined[count * ratio :]


def csa_chunk_positions(
    pending: torch.Tensor, current: torch.Tensor, ratio: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return exact block-first rotary anchors and the uncommitted position tail."""
    rows = torch.cat((pending, current), dim=0)
    complete = rows.shape[0] // ratio * ratio
    return rows[:complete:ratio].contiguous(), rows[complete:]


def csa_block_scores(query, keys, head_gate):
    """DSA weighted head reduction; head_gate already includes Q scales."""
    dots = torch.einsum("thd,bd->thb", query.float(), keys.float())
    return (dots.relu() * head_gate.float().unsqueeze(-1)).sum(1)


def pack_csa_scales(scales: torch.Tensor) -> torch.Tensor:
    """Pack four power-of-two FP32 scales as one opaque UE8M0x4 word."""
    exponents = (scales.contiguous().view(torch.int32) >> 23).to(torch.uint8)
    return exponents.view(torch.int32).squeeze(-1)


def dequantize_csa_groups(values: torch.Tensor, words: torch.Tensor) -> torch.Tensor:
    """Restore the four 32-channel groups before the dot product."""
    exponents = words.unsqueeze(-1).contiguous().view(torch.uint8).int()
    scales = (exponents << 23).view(torch.float32)
    return (values.float().unflatten(-1, (4, 32)) * scales.unsqueeze(-1)).flatten(-2)


def gather_csa_keys(cache, block_table, page_size, blocks, head_dim, *, group32=False):
    logical = torch.arange(blocks, device=cache.device)
    pages = block_table[logical // page_size].long()
    stored = cache[pages, logical % page_size, 0]
    keys = stored[:, :head_dim].contiguous().view(torch.float8_e4m3fn)
    dtype = torch.int32 if group32 else torch.float32
    scales = stored[:, head_dim:].contiguous().view(dtype).flatten()
    return keys, scales


def store_csa_index_keys(cache, slots, keys, scales) -> None:
    """Store packed rows using the compressed page owner's slot mapping."""
    rows = torch.cat(
        (
            keys.contiguous().view(torch.uint8),
            scales.reshape(-1, 1).view(torch.uint8),
        ),
        dim=-1,
    )
    if cache.is_cuda:
        from vllm.models.qwen4_exp.nvidia.ops.qsa import qsa_store_cache_rows

        qsa_store_cache_rows(cache, slots.contiguous(), rows)
    else:
        valid = slots >= 0
        pages, offsets = slots[valid] // cache.shape[1], slots[valid] % cache.shape[1]
        cache[pages, offsets, 0] = rows[valid]


@dataclass
class LingCSAIndexerMetadata(QSAIndexerMetadata):
    query_start_loc_cpu: torch.Tensor
    seq_lens_cpu_upper_bound: torch.Tensor | None

    @cached_property
    def chunks(self) -> list[tuple[int, int, int, int]]:
        # Speculative execution takes a separate path using device positions.
        # Materialize once per step, only when eager prefill needs host slices.
        lengths = self.seq_lens_cpu_upper_bound
        if lengths is None:
            lengths = self.seq_lens.cpu()
        starts = self.query_start_loc_cpu.tolist()
        return [
            (req, start, end, length)
            for req, (start, end, length) in enumerate(
                zip(starts, starts[1:], lengths.tolist())
            )
            if 0 < end - start <= length
        ]

    def tail_slots(self, ratio: int) -> torch.Tensor:
        # QSA retains the last ring's worth of tokens. Ling writes only
        # the unfinished group so completed groups never overwrite the ring.
        lengths = self.seq_lens.index_select(0, self.token_to_req)
        tail_start = lengths - lengths % ratio
        return self.slot_mapping.masked_fill(self.logical_positions < tail_start, -1)


class LingCSAIndexerMetadataBuilder(QSAIndexerMetadataBuilder):
    _cudagraph_support = AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> LingCSAIndexerMetadata:
        base = super().build(common_prefix_len, common_attn_metadata, fast_build)
        return LingCSAIndexerMetadata(
            **vars(base),
            query_start_loc_cpu=common_attn_metadata.query_start_loc_cpu,
            seq_lens_cpu_upper_bound=common_attn_metadata.seq_lens_cpu_upper_bound,
        )


class LingCSAIndexerBackend(QSAIndexerBackend):
    supported_kv_cache_dtypes = ["auto", "bfloat16", "fp8", "fp8_e4m3", "fp8_ds_mla"]

    @staticmethod
    def get_name() -> str:
        return "LING_CSA_INDEXER"

    @staticmethod
    def get_builder_cls():
        return LingCSAIndexerMetadataBuilder


class LingCSARawCache(QSARawKeyCache):
    def bind_kv_cache(self, kv_cache: torch.Tensor) -> None:
        # The ring stores only the unfinished compression group. A prefix hit
        # on a group boundary can start with a fresh, request-private ring;
        # all completed keys are already in the prefix-cacheable paged group.
        alignment = self.cache_config.cache_hit_alignment_tokens
        if (
            self.cache_config.enable_prefix_caching
            and alignment is not None
            and alignment % self.compress_ratio
        ):
            raise ValueError(
                f"Ling CSA prefix hits must align to {self.compress_ratio} tokens, "
                f"but the resolved hit alignment is {alignment}"
            )
        super().bind_kv_cache(kv_cache)

    def get_attn_backend(self):
        return LingCSAIndexerBackend


class LingCSACompressedCache(QSACompressedKeyCache):
    def get_attn_backend(self):
        return LingCSAIndexerBackend


def _hadamard(x: torch.Tensor) -> torch.Tensor:
    values = x.float()
    width = values.shape[-1]
    stride = 1
    while stride < width:
        shape = values.shape
        pairs = values.reshape(*shape[:-1], -1, 2, stride)
        left, right = pairs.unbind(-2)
        values = torch.stack((left + right, left - right), dim=-2).reshape(shape)
        stride *= 2
    return (values * width**-0.5).to(x.dtype)


class LingCSARotary(nn.Module):
    """Ling block/token RoPE with adjacent input pairs and split-half output."""

    def __init__(self, config):
        super().__init__()
        self.rope_dim = config.qk_rope_head_dim
        rope_parameters = copy.deepcopy(
            getattr(config, "rope_parameters", None)
            or getattr(config, "rope_scaling", None)
            or {"rope_type": "default", "rope_theta": config.rope_theta}
        )
        # The checkpoint already specifies the rotary width, not a full head.
        rope_parameters.pop("partial_rotary_factor", None)
        self.is_mrope = "mrope_section" in rope_parameters
        if self.is_mrope:
            if rope_parameters.get("video_rope") is False:
                raise NotImplementedError(
                    "Ling CSA currently requires the VideoRoPE frequency layout"
                )
            rope_type = rope_parameters.get("rope_type", "default")
            if rope_type not in (
                "default",
                "yarn",
                "bailing_mrope",
                "bailing_mrope_yarn",
            ):
                raise NotImplementedError(
                    f"Ling CSA does not support rope_type={rope_type}"
                )
            rope_parameters["rope_type"] = (
                "bailing_mrope_yarn"
                if rope_type in ("yarn", "bailing_mrope_yarn")
                else "bailing_mrope"
            )
        self.interleave = getattr(
            config, "indexer_rope_interleave", getattr(config, "rope_interleave", True)
        )
        max_position = config.max_position_embeddings
        if rope_parameters.get("rope_type") == "bailing_mrope":
            max_position = 4 * max_position + 1
            rope_parameters["fp32_cache"] = True
        self.embedding = get_rope(
            head_size=self.rope_dim,
            max_position=max_position,
            is_neox_style=True,
            rope_parameters=rope_parameters,
        )

    def forward(self, x, positions):
        rotary = x[..., : self.rope_dim]
        if self.interleave:
            rotary = rotary.unflatten(-1, (-1, 2)).transpose(-1, -2).flatten(-2)
        shape = rotary.shape
        flat = rotary.reshape(x.shape[0], -1).contiguous()
        rotated, _ = self.embedding(positions, flat, torch.empty_like(flat))
        return torch.cat((rotated.reshape(shape), x[..., self.rope_dim :]), dim=-1)


class LingCSAIndexer(nn.Module):
    def __init__(self, vllm_config, config, topk_indices_buffer, prefix, quant_config):
        super().__init__()
        if (
            not current_platform.is_cuda()
            or vllm_config.model_config.dtype != torch.bfloat16
        ):
            raise NotImplementedError(
                "Ling CSA bring-up requires CUDA and BF16 activations"
            )
        compilation = vllm_config.compilation_config
        supported_graph = (
            compilation.cudagraph_mode == CUDAGraphMode.FULL_DECODE_ONLY
            or (
                compilation.use_breakable_cudagraph
                and compilation.cudagraph_mode
                in (CUDAGraphMode.PIECEWISE, CUDAGraphMode.FULL_AND_PIECEWISE)
            )
        )
        if not vllm_config.model_config.enforce_eager and not supported_graph:
            raise ValueError(
                "Ling CSA supports eager, FULL_DECODE_ONLY, "
                "or breakable piecewise graphs"
            )
        spec = vllm_config.speculative_config
        self.speculative = spec is not None
        if spec is not None and not (
            spec.draft_model_config is not None
            and "LingV3ForCausalLMDSparkMLA" in spec.draft_model_config.architectures
            and vllm_config.model_config.max_model_len <= 32768
            and vllm_config.model_config.enforce_eager
        ):
            raise NotImplementedError(
                "Ling CSA speculative commit is not validated yet"
            )
        parallel = vllm_config.parallel_config
        if (
            parallel.decode_context_parallel_size != 1
            or parallel.prefill_context_parallel_size != 1
        ):
            raise NotImplementedError("Ling CSA bring-up requires DCP=PCP=1")
        from vllm.transformers_utils.configs.bailing_moe_v3_vl import (
            bailing_index_quant_group_size,
        )

        self.group32 = bailing_index_quant_group_size(config) == 32
        self.ratio = config.index_compress_ratio
        self.budget = config.index_topk
        self.use_fused_csa = current_platform.is_device_capability_family(100)
        self.head_dim = config.index_head_dim
        self.n_heads = config.index_n_heads
        self.rope_dim = config.qk_rope_head_dim
        self.max_decode_blocks = (
            vllm_config.model_config.max_model_len + self.ratio - 1
        ) // self.ratio
        self.use_fused_prefill = (
            self.use_fused_csa
            and (self.n_heads, self.head_dim, self.ratio, self.budget)
            == (32, 128, 4, 2048)
            and self.max_decode_blocks <= 65536
            and is_deep_gemm_supported()
        )
        if self.ratio <= 1 or self.budget <= 0 or self.budget % self.ratio:
            raise ValueError(
                "Ling CSA requires a positive token budget divisible by r > 1"
            )
        if (
            self.head_dim != 128
            or not 0 < self.rope_dim <= self.head_dim
            or self.rope_dim % 2
        ):
            raise ValueError(
                "Ling CSA requires index_head_dim=128 and an even RoPE width"
            )
        if any(
            getattr(config, name, 0)
            for name in (
                "index_init_tokens",
                "index_local_tokens",
                "index_skip_topk_offset",
            )
        ):
            raise NotImplementedError("Ling CSA forced-token windows are not supported")
        if (
            getattr(config, "index_topk_freq", 1) != 1
            or getattr(config, "index_topk_pattern", None) is not None
        ):
            raise NotImplementedError(
                "Ling CSA requires a fresh indexer at every MLA layer"
            )
        self.rotary = LingCSARotary(config)
        self.is_mrope = self.rotary.is_mrope
        self.topk_tokens = topk_indices_buffer.shape[1]
        self.topk_indices_buffer = topk_indices_buffer
        self.wq_b = ReplicatedLinear(
            config.q_lora_rank,
            self.n_heads * self.head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.wq_b",
        )
        self.wk = ReplicatedLinear(
            config.hidden_size,
            self.head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.wk",
        )
        self.weights_proj = ReplicatedLinear(
            config.hidden_size,
            self.n_heads,
            bias=False,
            quant_config=None,
            prefix=f"{prefix}.weights_proj",
        )
        self.weighted_pooling = getattr(config, "index_weighted_pooling", False)
        if self.weighted_pooling:
            self.wk_gate = ReplicatedLinear(
                config.hidden_size,
                self.head_dim,
                bias=False,
                quant_config=None,
                prefix=f"{prefix}.wk_gate",
            )
            self.wk_gate_ape = nn.Parameter(
                torch.empty(self.ratio, self.head_dim, dtype=torch.float32)
            )
        norm_type = str(getattr(config, "index_k_norm_type", None) or "rmsnorm").lower()
        eps = getattr(config, "index_k_norm_eps", None) or config.rms_norm_eps
        if norm_type in ("rms", "rmsnorm"):
            self.k_norm = RMSNorm(self.head_dim, eps=eps, dtype=torch.float32)
        elif norm_type in ("layer", "layernorm"):
            self.k_norm = LayerNorm(self.head_dim, eps=eps, dtype=torch.float32)
        else:
            raise ValueError(f"Unknown index_k_norm_type: {norm_type}")
        common = dict(
            cache_config=vllm_config.cache_config,
            compress_ratio=self.ratio,
            vllm_config=vllm_config,
        )
        self.raw_key_cache = LingCSARawCache(
            cache_rope_positions=self.is_mrope,
            head_size=2 * self.head_dim,
            dtype=torch.bfloat16,
            prefix=f"{prefix}.raw_key_cache",
            **common,
        )
        self.compressed_key_cache = LingCSACompressedCache(
            head_size=self.head_dim + 4,
            dtype=torch.uint8,
            prefix=f"{prefix}.compressed_key_cache",
            **common,
        )

    def _rope(self, x, positions):
        return self.rotary(x, positions)

    def _quantize(self, x):
        if (self.use_fused_csa or self.group32) and x.dtype == torch.bfloat16:
            from vllm.models.bailing_v3.nvidia.ops.csa_decode import hadamard_quant_128

            return hadamard_quant_128(x, group32=self.group32)
        rotated = _hadamard(x).contiguous()
        quant, scale = per_token_group_quant_fp8(
            rotated.reshape(-1, self.head_dim),
            32 if self.group32 else self.head_dim,
            eps=1e-4,
            use_ue8m0=True,
        )
        if self.group32:
            scale = pack_csa_scales(scale)
        return quant.reshape(x.shape), scale.reshape(x.shape[:-1])

    def _query_and_weights(self, qr, hidden_states, positions, *, fused_prefill=False):
        query = self.wq_b(qr)[0].reshape(-1, self.n_heads, self.head_dim)
        query, scales = self._quantize(self._rope(query, positions))
        weights = self.weights_proj(hidden_states)[0].to(torch.bfloat16).float()
        weights = weights * self.n_heads**-0.5
        if not self.group32:
            # Only a single scale per head can be folded into the gate.
            return query, weights * scales * self.head_dim**-0.5, None

        weights = (weights * self.head_dim**-0.5).bfloat16().float()
        if fused_prefill:
            return query, weights, scales
        return dequantize_csa_groups(query, scales).bfloat16(), weights, None

    def forward(self, hidden_states, qr, positions, rotary_emb=None):
        metadata = get_forward_context().attn_metadata
        if self.speculative:
            self.topk_indices_buffer[: hidden_states.shape[0]].fill_(-1)
            if not metadata:
                return self.topk_indices_buffer
            n = metadata[self.raw_key_cache.prefix].num_actual_tokens
            if n == 0:
                return self.topk_indices_buffer
            return self._forward_decode(
                hidden_states[:n], qr[:n], positions[..., :n], metadata
            )
        if isinstance(metadata, dict):
            raw = metadata[self.raw_key_cache.prefix]
            if (
                raw.num_actual_tokens
                and raw.num_prefills == 0
                and raw.decode_query_len == 1
            ):
                return self._forward_decode(hidden_states, qr, positions, metadata)
        return self._forward_eager(hidden_states, qr, positions, self.use_fused_prefill)

    def _forward_decode(self, hidden_states, qr, positions, metadata):
        from vllm.models.bailing_v3.nvidia.ops.csa_decode import (
            score_decode_keys,
            select_decode_indices,
            store_decode_keys,
            update_decode_ring,
        )

        raw = metadata[self.raw_key_cache.prefix]
        compressed = metadata[self.compressed_key_cache.prefix]
        count = hidden_states.shape[0]
        self.topk_indices_buffer[:count].fill_(-1)
        keys = self.wk(hidden_states)[0].to(torch.bfloat16)
        gates = (
            self.wk_gate(hidden_states)[0]
            if self.weighted_pooling
            else torch.zeros_like(keys)
        )
        packed = torch.cat((keys, gates), dim=-1).contiguous()
        position_rows = (
            positions[:, :count].T.contiguous() if self.is_mrope else positions[:count]
        )
        ring = self.raw_key_cache.key_cache.squeeze(2)
        pos_ring = self.raw_key_cache.rope_position_cache
        if pos_ring is not None:
            pos_ring = pos_ring.squeeze(2)
        if self.speculative:
            grouped, anchors, valid = gather_verify_groups(
                packed, position_rows, raw, ring, pos_ring, self.ratio
            )
            from vllm.models.qwen4_exp.nvidia.ops.qsa import qsa_store_cache_rows

            # Read the previous open group before overwriting any ring slot.
            qsa_store_cache_rows(
                self.raw_key_cache.key_cache, raw.slot_mapping[:count], packed
            )
            if pos_ring is not None:
                qsa_store_cache_rows(
                    self.raw_key_cache.rope_position_cache,
                    raw.slot_mapping[:count],
                    position_rows,
                )
        else:
            grouped, anchors, valid = update_decode_ring(
                packed, position_rows, raw, ring, pos_ring, self.ratio, self.head_dim
            )
        pooled = pool_csa_keys(
            grouped[..., : self.head_dim],
            grouped[..., self.head_dim :] if self.weighted_pooling else None,
            self.wk_gate_ape if self.weighted_pooling else None,
        )
        block_positions = anchors.T.contiguous() if self.is_mrope else anchors[:, 0]
        fp8, scales = self._quantize(
            self._rope(self.k_norm.forward_native(pooled), block_positions)
        )
        cache = self.compressed_key_cache.kv_cache
        store_decode_keys(cache, fp8, scales, raw, compressed, valid, self.ratio)
        query, weights, _ = self._query_and_weights(
            qr, hidden_states, positions[..., :count]
        )
        k = self.budget // self.ratio
        fused_select = (
            self.use_fused_csa
            and (k & (k - 1)) == 0
            and k <= 2048
            and k <= self.max_decode_blocks <= 32768
            and self.budget + self.ratio - 1 <= 8192
        )
        scores = score_decode_keys(
            query,
            weights,
            cache,
            raw,
            compressed,
            valid,
            self.ratio,
            self.max_decode_blocks,
            skip_up_to=k if fused_select else 0,
            group32=self.group32,
        )
        if fused_select:
            select_decode_indices(
                scores,
                raw.logical_positions,
                valid,
                self.topk_indices_buffer,
                self.ratio,
                self.budget,
            )
            return self.topk_indices_buffer
        visible = torch.where(valid, raw.logical_positions[:count] + 1, 0)
        selected = csa_select_tokens(scores, visible, self.ratio, self.budget)
        self.topk_indices_buffer[:count, : selected.shape[1]].copy_(selected)
        return self.topk_indices_buffer

    def forward_reference(self, hidden_states, qr, positions, rotary_emb=None):
        return self._forward_eager(hidden_states, qr, positions, False)

    @eager_break_during_capture
    def _forward_eager(self, hidden_states, qr, positions, use_fused_prefill):
        metadata = get_forward_context().attn_metadata
        # Include capture padding, but leave rows outside this batch untouched.
        self.topk_indices_buffer[: hidden_states.shape[0]].fill_(-1)
        if metadata is None:
            return self.topk_indices_buffer
        if not isinstance(metadata, dict):
            raise NotImplementedError("Ling CSA does not support microbatch metadata")
        raw = metadata[self.raw_key_cache.prefix]
        compressed = metadata[self.compressed_key_cache.prefix]
        count = raw.num_actual_tokens
        if count == 0:
            return self.topk_indices_buffer
        x = hidden_states[:count]
        if self.is_mrope:
            if positions.ndim != 2 or positions.shape[0] != 3:
                raise ValueError("Ling CSA mRoPE expects [3, tokens] positions")
            position_rows = positions[:, :count].transpose(0, 1).to(torch.int64)
        elif positions.ndim != 1:
            raise ValueError("Ling CSA text RoPE expects one position axis")
        keys = self.wk(x)[0].to(torch.bfloat16)
        gates = self.wk_gate(x)[0] if self.weighted_pooling else torch.zeros_like(keys)
        projected = torch.cat((keys, gates), dim=-1)
        query, weights, q_scales = self._query_and_weights(
            qr[:count], x, positions[..., :count], fused_prefill=use_fused_prefill
        )
        from vllm.models.qwen4_exp.nvidia.ops.qsa import qsa_store_cache_rows

        cached = self.compressed_key_cache.kv_cache
        ring = self.raw_key_cache.key_cache
        position_ring = self.raw_key_cache.rope_position_cache
        ring_ids = raw.block_table[:, 0]
        live = ring_ids > 0
        safe_ids = ring_ids.clamp_min(0)
        previous_keys = ring.squeeze(2).index_select(0, safe_ids)
        if position_ring is not None:
            previous_positions = position_ring.squeeze(2).index_select(0, safe_ids)
            previous_positions.masked_fill_(~live[:, None, None], 0)
        # Dummy requests can have a null ring and stale compressed pages.
        tables = compressed.block_table.masked_fill(~live[:, None], 0)
        for req, start, end, length in raw.chunks:
            prefix = length - (end - start)
            carried = prefix % self.ratio
            previous = previous_keys[req, :carried]
            pooled, _ = csa_pool_chunk(
                previous,
                projected[start:end],
                self.ratio,
                self.weighted_pooling,
                self.wk_gate_ape if self.weighted_pooling else None,
            )
            complete = pooled.shape[0]
            if self.is_mrope:
                assert position_ring is not None
                anchors, _ = csa_chunk_positions(
                    previous_positions[req, :carried],
                    position_rows[start:end],
                    self.ratio,
                )
                block_positions = anchors.transpose(0, 1).contiguous()
            else:
                block_positions = (
                    torch.arange(complete, device=x.device) * self.ratio
                    + prefix
                    - carried
                )
            if complete:
                normalized = self.k_norm.forward_native(pooled)
                fp8, scales = self._quantize(self._rope(normalized, block_positions))
                # Each completed group's final token owns its compressed slot.
                first = start + self.ratio - carried - 1
                slots = compressed.slot_mapping[first : end : self.ratio]
                slots = slots.masked_fill(~live[req] | (slots < cached.shape[1]), -1)
                store_csa_index_keys(cached, slots, fp8, scales)
            if use_fused_prefill:
                from vllm.models.bailing_v3.nvidia.ops.csa_prefill import (
                    csa_prefill_indices,
                )

                csa_prefill_indices(
                    query[start:end],
                    weights[start:end],
                    cached,
                    tables[req],
                    compressed.storage_block_size,
                    prefix,
                    self.ratio,
                    self.budget,
                    self.topk_indices_buffer[start:end],
                    q_scales=q_scales[start:end] if q_scales is not None else None,
                )
                continue
            total_blocks = length // self.ratio
            k, scales = gather_csa_keys(
                cached,
                tables[req],
                compressed.storage_block_size,
                total_blocks,
                self.head_dim,
                group32=self.group32,
            )
            k = dequantize_csa_groups(k, scales) if self.group32 else k.float()
            # Bound [rows, heads, blocks] score scratch to approximately 16 MiB.
            tile = max(1, min(128, 4_194_304 // max(1, self.n_heads * total_blocks)))
            for lo in range(start, end, tile):
                hi = min(lo + tile, end)
                scores = csa_block_scores(query[lo:hi], k, weights[lo:hi])
                if not self.group32:
                    scores = scores * scales
                visible = torch.arange(
                    lo - start + prefix + 1, hi - start + prefix + 1, device=x.device
                )
                selected = csa_select_tokens(scores, visible, self.ratio, self.budget)
                self.topk_indices_buffer[lo:hi, : selected.shape[1]].copy_(selected)
        tail_slots = raw.tail_slots(self.ratio)
        qsa_store_cache_rows(ring, tail_slots, projected)
        if position_ring is not None:
            qsa_store_cache_rows(position_ring, tail_slots, position_rows)
        valid = live.index_select(0, raw.token_to_req) & (raw.logical_positions >= 0)
        self.topk_indices_buffer[:count].masked_fill_(~valid[:, None], -1)
        return self.topk_indices_buffer
