# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ling's latent, sigmoid-routed FP8 x FP4 experts on DeepGEMM."""

import torch
from torch import nn
from transformers import PretrainedConfig

import vllm.envs as envs
from vllm.config import VllmConfig
from vllm.distributed import get_ep_group, get_tp_group
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe import (
    MEGA_MOE_MXFP4,
    DeepGemmMegaMoEExperts,
    MegaMoEActivation,
)
from vllm.model_executor.layers.fused_moe.router.router_factory import (
    create_fused_moe_router,
)
from vllm.model_executor.layers.quantization.fp8 import Fp8Config
from vllm.model_executor.layers.quantization.modelopt import ModelOptMxFp8Config
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp4Static
from vllm.models.common.ops.sequence_parallel import sp_padding_mask
from vllm.utils.math_utils import cdiv

logger = init_logger(__name__)


class BailingMegaMoE(nn.Module):
    def __init__(
        self,
        vc: VllmConfig,
        config: PretrainedConfig,
        latent_size: int,
        bias: torch.Tensor,
        clamp: float | None,
        prefix: str,
    ):
        super().__init__()
        quant = vc.quant_config
        mxfp4 = (
            isinstance(quant, ModelOptMxFp8Config)
            and quant.routed_expert_weight_key() == kMxfp4Static
        ) or (isinstance(quant, Fp8Config) and quant.store_dtype == "mxfp4")
        if not mxfp4 or quant.is_layer_excluded(prefix):
            raise ValueError(f"{prefix}: Ling MegaMoE requires MXFP4 routed weights.")
        ep = get_ep_group()
        tp = get_tp_group()
        pc = vc.parallel_config
        start = ep.rank_in_group // tp.world_size * tp.world_size
        if (
            not pc.enable_expert_parallel
            or ep.world_size != pc.data_parallel_size * tp.world_size
            or ep.ranks[start : start + tp.world_size] != tp.ranks
            or pc.expert_placement_strategy != "linear"
            or pc.enable_eplb
            or config.num_experts % ep.world_size
        ):
            raise ValueError(
                "Ling MegaMoE requires the EP group to contain the stage's TP groups "
                "in DP-major order and use "
                "static linear expert placement."
            )
        local = config.num_experts // ep.world_size
        self.cross_dp = pc.data_parallel_size > 1
        self.routed_experts = DeepGemmMegaMoEExperts(
            vc,
            num_experts=config.num_experts,
            num_local_experts=local,
            experts_start_idx=ep.rank_in_group * local,
            top_k=config.num_experts_per_tok,
            hidden_size=latent_size,
            intermediate_size=config.moe_intermediate_size,
            activation=MegaMoEActivation(name="powlu_3p5", clamp=clamp),
            weight_format=MEGA_MOE_MXFP4,
            fast_math=False,
            max_num_tokens=cdiv(
                vc.scheduler_config.max_num_batched_tokens, tp.world_size
            ),
            prefix=f"{prefix}.routed_experts",
        )
        self.router = create_fused_moe_router(
            top_k=config.num_experts_per_tok,
            global_num_experts=config.num_experts,
            renormalize=True,
            use_grouped_topk=True,
            num_expert_group=config.n_group,
            topk_group=config.topk_group,
            scoring_func="sigmoid",
            e_score_correction_bias=bias,
            routed_scaling_factor=getattr(config, "routed_scaling_factor", 1.0),
        )
        # Rendezvous before the first stage starts sending PP activations.
        self.routed_experts.get_symm_buffer()
        logger.info_once(
            "Ling PowLU MegaMoE: attention TP ranks %s, expert ranks %s.",
            tuple(tp.ranks),
            tuple(ep.ranks),
        )

    def serve_peers(self, hidden_states: torch.Tensor) -> None:
        """Join the EP collective even when this attention group has no rows."""
        if self.cross_dp:
            experts = self.routed_experts
            x = hidden_states.new_empty((0, experts.hidden_size))
            weights = x.new_empty((0, experts.top_k), dtype=torch.float32)
            experts(x, weights, weights.to(torch.int32))

    def forward(self, hidden_states, router_logits, full_hidden):
        ctx = None
        if envs.VLLM_MOE_SKIP_PADDING and is_forward_context_available():
            # Both the router and the expert input packer read the context mask.
            ctx = get_forward_context()
            saved = ctx.is_padding
            ctx.is_padding = sp_padding_mask(
                saved[: full_hidden.shape[0]] if saved is not None else None,
                full_hidden,
            )
        try:
            weights, ids = self.router.select_experts(
                hidden_states, router_logits, torch.int32
            )
            return self.routed_experts(hidden_states, weights, ids)
        finally:
            if ctx is not None:
                ctx.is_padding = saved
