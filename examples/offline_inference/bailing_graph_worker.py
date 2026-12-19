# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Read-only graph evidence through vLLM's named worker-extension RPC API."""


class LingGraphWorkerExtension:
    def ling_arm_layer_trace(self, directory):
        import re
        from pathlib import Path

        import torch

        from vllm.forward_context import get_forward_context
        from vllm.model_executor.models.bailing_moe_v3 import (
            BailingMoeV3DecoderLayer,
            BailingMoeV3KimiDeltaAttention,
        )

        if self.rank != 0:
            return 0
        target = Path(directory) / "layer-trace"
        target.mkdir(parents=True, exist_ok=True)
        counts = {}

        def selected_length():
            metadata = get_forward_context().attn_metadata
            for value in metadata.values():
                lengths = getattr(value, "seq_lens", None)
                if lengths is not None:
                    length = int(lengths.max().item())
                    return (
                        length
                        if length in (512, 1024, 1536, 2048, 2053, 2054)
                        else None
                    )
            return None

        def saved(value, keep_full=False):
            if isinstance(value, torch.Tensor):
                if value.ndim >= 2 and not keep_full:
                    value = value.reshape(-1, value.shape[-1])[-4:]
                return value.detach().cpu().clone()
            if isinstance(value, (tuple, list)):
                return [saved(item, keep_full) for item in value]
            return value

        def make_trace(name):
            def trace(module, inputs, output):
                length = selected_length()
                if length is None:
                    return
                key = (name, length)
                ordinal = counts.get(key, 0)
                counts[key] = ordinal + 1
                result = (
                    inputs[2]
                    if isinstance(module, BailingMoeV3KimiDeltaAttention)
                    else output
                )
                torch.save(
                    dict(
                        inputs=saved(inputs, length == 512),
                        output=saved(result, length == 512),
                    ),
                    target / f"{name}-len{length}-call{ordinal}.pt",
                )

            return trace

        handles = []
        for name, module in self.model_runner.model.named_modules():
            match = re.search(r"\.layers\.(\d+)(\.|$)", name)
            if match is None:
                continue
            layer = int(match[1])
            if isinstance(module, BailingMoeV3DecoderLayer) or (
                layer < 6
                and (
                    not list(module.children())
                    or isinstance(module, BailingMoeV3KimiDeltaAttention)
                )
            ):
                handles.append(module.register_forward_hook(make_trace(name)))
        self.ling_layer_trace_handles = handles
        return len(handles)

    def ling_arm_csa_trace(self, directory):
        import re
        from pathlib import Path

        import torch

        from vllm.forward_context import get_forward_context
        from vllm.model_executor.layers.bailing_csa import (
            LingCSAIndexer,
            csa_block_scores,
        )

        if self.rank not in (0, 8):
            return 0
        target = Path(directory) / "csa-trace"
        target.mkdir(parents=True, exist_ok=True)
        counts = {}

        def trace(module, inputs, output):
            hidden, qr, positions = inputs[:3]
            metadata = get_forward_context().attn_metadata
            raw = metadata[module.raw_key_cache.prefix]
            lengths = raw.seq_lens.tolist()
            if max(lengths, default=0) not in (2053, 2054):
                return
            request = lengths.index(max(lengths))
            row = int(raw.query_start_loc[request + 1].item()) - 1
            count = raw.num_actual_tokens
            compressed = metadata[module.compressed_key_cache.prefix]
            blocks = lengths[request] // module.ratio
            logical = torch.arange(blocks, device=hidden.device)
            pages = compressed.block_table[
                request, logical // compressed.storage_block_size
            ].long()
            stored = module.compressed_key_cache.kv_cache[
                pages, logical % compressed.storage_block_size, 0
            ].clone()
            query = module.wq_b(qr[:count])[0].reshape(
                count, module.n_heads, module.head_dim
            )
            query, q_scale = module._quantize(
                module._rope(query, positions[..., :count])
            )
            weights = module.weights_proj(hidden[:count])[0].to(torch.bfloat16).float()
            weights = weights * module.n_heads**-0.5 * q_scale * module.head_dim**-0.5
            keys = (
                stored[:, : module.head_dim]
                .contiguous()
                .view(torch.float8_e4m3fn)
                .float()
            )
            scales = (
                stored[:, module.head_dim :].contiguous().view(torch.float32).flatten()
            )
            scores = (
                csa_block_scores(query[row : row + 1], keys, weights[row : row + 1])
                * scales
            )
            layer = int(re.search(r"\.layers\.(\d+)\.", module.raw_key_cache.prefix)[1])
            key = (layer, lengths[request])
            ordinal = counts.get(key, 0)
            counts[key] = ordinal + 1
            torch.save(
                dict(
                    hidden=hidden[row].detach().cpu(),
                    qr=qr[row].detach().cpu(),
                    positions=positions[..., row].cpu(),
                    keys_bytes=stored.cpu(),
                    query_bytes=query[row].view(torch.uint8).cpu(),
                    weights=weights[row].cpu(),
                    scores=scores.cpu(),
                    selected=output[row].cpu(),
                    pages=pages.cpu(),
                ),
                target / f"rank{self.rank}-layer{layer}-len{key[1]}-call{ordinal}.pt",
            )

        self.ling_trace_handles = [
            module.register_forward_hook(trace)
            for module in self.model_runner.model.modules()
            if isinstance(module, LingCSAIndexer)
        ]
        return len(self.ling_trace_handles)

    def ling_graph_stats(self):
        from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphWrapper

        captures = [
            entry.capture
            for wrapper in BreakableCUDAGraphWrapper._all_instances
            for entry in wrapper.entries.values()
            if entry.capture is not None
        ]
        full = len(self.model_runner.cudagraph_manager.graphs)
        return dict(
            rank=self.rank,
            mode=str(self.vllm_config.compilation_config.cudagraph_mode),
            full_graphs=full,
            piecewise_entries=len(captures),
            graph_segments=full + sum(c.num_graphs for c in captures),
            eager_segments=sum(c.num_eager_breaks for c in captures),
        )
