# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Load a real Ling Max checkpoint and record ordinary/chunked generation."""

import argparse
import json
import math
from pathlib import Path


def scored_records(outputs):
    records = []
    for result in outputs:
        completion = result.outputs[0]
        if not completion.token_ids or completion.logprobs is None:
            raise AssertionError("Checkpoint produced no scored output tokens")
        selected_logprobs = [
            row[token].logprob
            for token, row in zip(completion.token_ids, completion.logprobs)
        ]
        if not all(math.isfinite(value) for value in selected_logprobs):
            raise AssertionError("Non-finite selected-token log probabilities")
        records.append(
            {
                "prompt_token_ids": result.prompt_token_ids,
                "output_token_ids": list(completion.token_ids),
                "text": completion.text,
                "selected_logprobs": selected_logprobs,
            }
        )
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--pipeline-parallel-size", type=int, default=1)
    parser.add_argument("--piecewise-cudagraph", action="store_true")
    parser.add_argument("--repeat", action="store_true")
    parser.add_argument("--serial-requests", action="store_true")
    parser.add_argument("--teacher-token", type=int)
    parser.add_argument("--trace-csa", action="store_true")
    parser.add_argument("--trace-layers", action="store_true")
    parser.add_argument("--full-decode-cudagraph", action="store_true")
    parser.add_argument("--nnodes", type=int, default=1)
    parser.add_argument("--node-rank", type=int, default=0)
    parser.add_argument("--master-addr", default="127.0.0.1")
    parser.add_argument("--master-port", type=int, default=29501)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--max-num-batched-tokens", type=int, default=1024)
    parser.add_argument("--max-tokens", type=int, default=16)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument(
        "--safetensors-load-strategy", choices=["lazy", "eager", "prefetch"]
    )
    parser.add_argument(
        "--attention-config",
        type=json.loads,
        help="JSON attention overrides, as accepted by vllm serve.",
    )
    parser.add_argument("--moe-backend", default="auto")
    parser.add_argument("--linear-backend", default="auto")
    parser.add_argument("--disable-flashinfer-autotune", action="store_true")
    parser.add_argument("--exercise-csa", action="store_true")
    parser.add_argument("--image", type=Path)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    from vllm import LLM, SamplingParams

    engine_kwargs = dict(
        model=args.model,
        trust_remote_code=args.trust_remote_code,
        tensor_parallel_size=args.tensor_parallel_size,
        pipeline_parallel_size=args.pipeline_parallel_size,
        nnodes=args.nnodes,
        node_rank=args.node_rank,
        master_addr=args.master_addr,
        master_port=args.master_port,
        distributed_executor_backend="mp",
        dtype="bfloat16",
        max_model_len=args.max_model_len,
        max_num_batched_tokens=args.max_num_batched_tokens,
        max_num_seqs=2,
        gpu_memory_utilization=args.gpu_memory_utilization,
        safetensors_load_strategy=args.safetensors_load_strategy,
        enforce_eager=not (args.piecewise_cudagraph or args.full_decode_cudagraph),
        worker_extension_cls="examples.offline_inference.bailing_graph_worker.LingGraphWorkerExtension",
        enable_prefix_caching=False,
        enable_chunked_prefill=True,
        seed=42,
        kernel_config={
            "moe_backend": args.moe_backend,
            "linear_backend": args.linear_backend,
            "enable_flashinfer_autotune": not args.disable_flashinfer_autotune,
        },
    )
    if args.attention_config is not None:
        engine_kwargs["attention_config"] = args.attention_config
    if args.piecewise_cudagraph:
        engine_kwargs["compilation_config"] = {
            "cudagraph_mode": "PIECEWISE",
            "cudagraph_num_of_warmups": 1,
            "decode_cudagraph_capture_request_sizes": [],
            "prefill_cudagraph_capture_token_sizes": [1, 2, 32, 128, 512],
        }
    if args.full_decode_cudagraph:
        engine_kwargs["compilation_config"] = {
            "mode": 0,
            "cudagraph_mode": "FULL_DECODE_ONLY",
            "cudagraph_num_of_warmups": 1,
            "decode_cudagraph_capture_request_sizes": [1, 2],
            "prefill_cudagraph_capture_token_sizes": [],
        }
    if args.node_rank > 0:
        from vllm.engine.arg_utils import EngineArgs
        from vllm.v1.executor.multiproc_executor import MultiprocExecutor

        config = EngineArgs(**engine_kwargs).create_engine_config(headless=True)
        executor = MultiprocExecutor(config, monitor_workers=False)
        executor.start_worker_monitor(inline=True)
        return
    llm = LLM(**engine_kwargs)
    if args.trace_csa:
        llm.collective_rpc("ling_arm_csa_trace", args=(str(args.output.parent),))
    if args.trace_layers:
        llm.collective_rpc("ling_arm_layer_trace", args=(str(args.output.parent),))
    prompts = ["Explain why the sky appears blue.", "计算 17 加 25，并简要说明。"]
    if args.image is not None:
        from PIL import Image

        from vllm.model_executor.models.bailing_moe_v3_vl import (
            BailingMoeV3VLForConditionalGeneration,
        )

        if llm.llm_engine.model_config.hf_config.model_type != "bailing_moe_v3_vl":
            raise ValueError("--image requires a Bailing V3 VL checkpoint")
        with Image.open(args.image) as source:
            picture = source.convert("RGB")
        placeholder = BailingMoeV3VLForConditionalGeneration.get_placeholder_str(
            "image", 0
        )
        prompts.append(
            {
                "prompt": f"{placeholder}\nDescribe this image in detail.",
                "multi_modal_data": {"image": picture},
            }
        )
    if args.exercise_csa:
        cfg = llm.llm_engine.model_config.hf_text_config
        ratio = getattr(cfg, "index_compress_ratio", 1)
        budget = getattr(cfg, "index_topk", 0)
        if ratio <= 1 or budget <= 0:
            raise ValueError(
                "The checkpoint does not enable CSA; do not invent indexer settings"
            )
        length = budget + ratio + 1
        if length + args.max_tokens > args.max_model_len:
            raise ValueError("Increase max-model-len to exercise beyond the CSA budget")
        tokens = llm.get_tokenizer().encode(
            "A long history of science and mathematics. "
        )
        token_ids = (tokens * ((length + len(tokens) - 1) // len(tokens)))[:length]
        prompts.append({"prompt_token_ids": token_ids})
    params = SamplingParams(
        temperature=0,
        max_tokens=args.max_tokens,
        logprobs=1,
        allowed_token_ids=(
            [args.teacher_token] if args.teacher_token is not None else None
        ),
    )

    def generate_queued():
        results = []
        batches = (
            [[prompt] for prompt in prompts] if args.serial_requests else [prompts]
        )
        for batch in batches:
            llm.sleep(level=0)
            llm.enqueue(batch, params, use_tqdm=False)
            llm.wake_up(tags=["scheduling"])
            results.extend(llm.wait_for_completion(use_tqdm=False))
        return results

    outputs = generate_queued()
    records = scored_records(outputs)
    args.output.write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n")
    if args.piecewise_cudagraph or args.full_decode_cudagraph:
        captures = llm.collective_rpc("ling_graph_stats")
        args.output.with_suffix(".graphs.json").write_text(
            json.dumps(captures, indent=2) + "\n"
        )
        assert all(c["graph_segments"] > 0 for c in captures), captures
    if args.repeat or args.piecewise_cudagraph or args.full_decode_cudagraph:
        repeated = scored_records(generate_queued())
        args.output.with_suffix(".repeat.json").write_text(
            json.dumps(repeated, ensure_ascii=False, indent=2) + "\n"
        )
        assert [r["output_token_ids"] for r in repeated] == [
            r["output_token_ids"] for r in records
        ], "Repeated requests changed greedy output"
    print(f"Recorded {len(records)} requests in {args.output}")


if __name__ == "__main__":
    main()
