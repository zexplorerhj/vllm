# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ling Max BF16 MLA draft with head-wise gates and latent PowLU experts."""

from collections.abc import Iterable

import torch
from torch import nn

from vllm.config import VllmConfig
from vllm.model_executor.layers.fused_moe.layer import (
    fused_moe_make_expert_params_mapping,
)
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import ColumnParallelLinear
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from .model import (
    BailingMoeV3MoE,
    _apply_mla_gate,
)
from vllm.models.kimi_k3.nvidia.dspark_mla import (
    K3DSparkAttention,
    K3DSparkForCausalLM,
    K3DSparkModel,
)


class LingDraftAttention(K3DSparkAttention):
    def __init__(self, config, cache_config, prefix):
        super().__init__(
            config=config,
            hidden_size=config.hidden_size,
            num_heads=config.num_attention_heads,
            qk_nope_head_dim=config.qk_nope_head_dim,
            qk_rope_head_dim=config.qk_rope_head_dim,
            v_head_dim=config.v_head_dim,
            q_lora_rank=config.q_lora_rank,
            kv_lora_rank=config.kv_lora_rank,
            cache_config=cache_config,
            quant_config=None,
            prefix=prefix,
            use_rope=True,
            non_causal_multi_token_decode=True,
        )
        from vllm.v1.attention.backends.mla.triton_mla import TritonMLAImpl

        if not isinstance(self.impl, TritonMLAImpl):
            raise ValueError("Ling MLA DSpark requires attention_backend=TRITON_MLA")
        # The anchor sees W history tokens and the entire non-causal query block.
        self.impl.decode_sliding_window = config.swa_window_size + config.block_size
        self.g_proj = ColumnParallelLinear(
            config.hidden_size,
            config.num_attention_heads,
            bias=False,
            prefix=f"{prefix}.g_proj",
        )

    def forward(self, positions, hidden_states):
        x, _ = self._forward_q_lora(positions, hidden_states)
        gate, _ = self.g_proj(hidden_states)
        return self.o_proj(_apply_mla_gate(x, gate, x.dtype, max_model=True))[0]


class LingDraftLayer(nn.Module):
    def __init__(self, *, vllm_config, config, layer_idx, start_layer_id, prefix):
        super().__init__()
        name = f"{prefix}.layers.{start_layer_id + layer_idx}"
        self.self_attn = LingDraftAttention(
            config, vllm_config.cache_config, name + ".self_attn"
        )
        self.mlp = BailingMoeV3MoE(config, layer_id=layer_idx, prefix=name + ".mlp")
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

    def forward(self, positions, hidden_states):
        h = (
            self.self_attn(positions, self.input_layernorm(hidden_states))
            + hidden_states
        )
        return h + self.mlp(self.post_attention_layernorm(h))


class LingDraftModel(K3DSparkModel):
    decoder_layer_cls = LingDraftLayer

    def forward(self, input_ids, positions, inputs_embeds=None):
        h = self.embed_input_ids(input_ids) if inputs_embeds is None else inputs_embeds
        for layer in self.layers:
            h = layer(positions, h)
        return self.final_norm(h)


class LingV3ForCausalLMDSparkMLA(K3DSparkForCausalLM):
    model_cls = LingDraftModel

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        spec = vllm_config.speculative_config
        assert spec is not None
        target = vllm_config.model_config
        config = spec.draft_model_config.hf_config
        if spec.enable_adaptive_verification:
            raise NotImplementedError("Ling MLA DSpark requires static verification")
        if (
            config.target_depth != target.get_total_num_hidden_layers()
            or config.target_hidden_size != target.get_hidden_size()
            or config.vocab_size != target.get_vocab_size()
            or config.block_size != spec.num_speculative_tokens
            or config.target_layer_ids != config.eagle_aux_hidden_state_layer_ids
            or not config.target_attn_input
            or config.target_attn_input_strategy != "mixed"
        ):
            raise ValueError("Incompatible Ling Max DSpark configuration")
        super().__init__(vllm_config=vllm_config, prefix=prefix)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        params = dict(self.named_parameters())
        loaded: set[str] = set()
        experts = fused_moe_make_expert_params_mapping(
            self,
            ckpt_gate_proj_name="gate_proj",
            ckpt_down_proj_name="down_proj",
            ckpt_up_proj_name="up_proj",
            num_experts=self.config.num_experts,
        )

        def put(name, weight, *args, **kwargs):
            param = params[name]
            getattr(param, "weight_loader", default_weight_loader)(
                param, weight, *args, **kwargs
            )
            loaded.add(name)

        for key, w in weights:
            if not key.startswith("dspark."):
                raise ValueError(f"Unexpected draft tensor {key}")
            name = "model." + key.removeprefix("dspark.")
            name = name.replace(".attention.", ".self_attn.").replace(
                ".dense.", ".o_proj."
            )
            name = (
                name.replace(".target_proj.", ".context_proj.")
                .replace(".target_norm.", ".context_norm.")
                .replace(".final_layernorm.", ".final_norm.")
            )
            if ".mlp.experts." in name:
                for dest, src, eid, shard in experts:
                    if src in name:
                        mapped = name.replace(src, dest)
                        put(mapped, w, mapped, expert_id=eid, shard_id=shard)
                        break
                else:
                    raise ValueError(f"Unmapped draft expert {key}")
                continue
            if ".kv_a_proj_with_mqa." in name:
                put("model.context_kv_proj.weight", w, int(name.split(".")[2]))
            for src, dest, part in (
                (".kv_a_proj_with_mqa.", ".fused_qkv_a_proj.", 1),
                (".q_a_proj.", ".fused_qkv_a_proj.", 0),
                (".gate_proj.", ".gate_up_proj.", 0),
                (".up_proj.", ".gate_up_proj.", 1),
            ):
                if src in name:
                    put(name.replace(src, dest), w, part)
                    break
            else:
                put(name, w)
        return loaded
