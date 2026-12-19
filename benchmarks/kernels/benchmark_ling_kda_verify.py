# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare Ling KDA post-projection kernels on B300 under spec5 graph replay."""

import argparse
import json
import statistics

import torch

from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_update
from vllm.third_party.flash_linear_attention.ops.kda import (
    fused_kda_gate,
    fused_recurrent_kda_fwd,
    rms_norm_gated,
)
from vllm.utils.flashinfer import flashinfer_packed_fused_kda_decode


@torch.inference_mode()
def check(n: int) -> dict:
    """Time both graphs after three consecutive, changing accept masks."""
    h, d, t = 96, 128, 6
    dim = h * d
    a = n * t

    def rand(*shape, dtype=torch.bfloat16):
        return torch.randn(*shape, device="cuda", dtype=dtype)

    raw = rand(a, 3 * dim + h)
    x, beta = raw.split([3 * dim, h], -1)
    gate = rand(a, dim)
    og = rand(a, h, d)
    log_a = rand(h, dtype=torch.float32) * 0.25
    bias = rand(dim, dtype=torch.float32) - 2
    weight = rand(3, dim, 4, dtype=torch.float32) * 0.35
    packed = weight.transpose(1, 2).contiguous()
    nw = rand(d) * 0.1 + 1
    norm = nw.float()
    slots = (torch.arange(a, dtype=torch.int32, device="cuda") + 1).reshape(n, t)
    starts = torch.arange(0, a + 1, t, dtype=torch.int32, device="cuda")
    accepted = torch.ones(n, dtype=torch.int32, device="cuda")
    init_c = rand(a + 1, 8, dim * 3)
    init_s = rand(a + 1, h, d, d, dtype=torch.float32) * 0.05
    c0, c1 = init_c.clone(), init_c.clone()
    s0, s1 = init_s.clone(), init_s.clone()
    out = torch.empty(1, a, h, d, device="cuda", dtype=torch.bfloat16)
    work = torch.empty_like(raw)

    def candidate():
        flashinfer_packed_fused_kda_decode(
            x=x,
            weight=packed,
            conv_state=c1.transpose(1, 2),
            raw_gate=gate.view(1, a, h, d),
            raw_beta=beta.unsqueeze(0),
            A_log=log_a,
            dt_bias=bias,
            state_indices=slots,
            query_start_loc=starts,
            num_accepted_tokens=accepted,
            state=s1,
            output_gate=og,
            norm_weight=norm,
            lower_bound=-5.0,
            norm_eps=1e-6,
            output=out,
        )
        return out

    def baseline():
        b = beta.float().sigmoid().unsqueeze(0)
        g = fused_kda_gate(gate, log_a, d, g_bias=bias, lower_bound=-5.0).unsqueeze(0)
        qkv = []
        for plane, conv, w, dest in zip(
            x.chunk(3, -1),
            c0.transpose(1, 2).chunk(3, 1),
            weight,
            work[:, : 3 * dim].chunk(3, -1),
            strict=True,
        ):
            y = causal_conv1d_update(
                plane,
                conv,
                w,
                None,
                activation="silu",
                conv_state_indices=slots[:, 0],
                num_accepted_tokens=accepted,
                query_start_loc=starts,
                max_query_len=t,
                validate_data=False,
                out=dest,
            )
            qkv.append(y.view(1, a, h, d).contiguous())
        core, _ = fused_recurrent_kda_fwd(
            *qkv,
            g=g,
            beta=b,
            scale=d**-0.5,
            initial_state=s0,
            inplace_final_state=True,
            cu_seqlens=starts,
            ssm_state_indices=slots,
            num_accepted_tokens=accepted,
            use_qk_l2norm_in_kernel=True,
        )
        return rms_norm_gated(core, og, nw, None, activation="sigmoid", eps=1e-6)

    def capture(fn):
        for _ in range(3):
            fn()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            y = fn()
        return graph, y

    ref, expected = capture(baseline)
    test, actual = capture(candidate)
    for c, s in [(c0, s0), (c1, s1)]:
        c.copy_(init_c)
        s.copy_(init_s)
    cases = []

    def errors(a, b):
        diff = (a.float() - b.float()).flatten()
        return dict(
            rel=(diff.norm() / a.float().norm()).item(), max=diff.abs().max().item()
        )

    for k in range(3):
        raw.normal_()
        gate.normal_()
        og.normal_()
        accepted.copy_((torch.arange(n, device="cuda", dtype=torch.int32) + k) % 6 + 1)
        ref.replay()
        test.replay()
        torch.cuda.synchronize()
        result = dict(
            out=errors(expected, actual),
            ssm=errors(s0, s1),
            conv_equal=torch.equal(c0, c1),
            null_equal=torch.equal(s1[0], init_s[0]),
        )
        cases.append(result)
        print("VERIFY", n, k, result, flush=True)

    def measure(g):
        start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        for _ in range(5):
            g.replay()
        start.record()
        for _ in range(60):
            g.replay()
        end.record()
        end.synchronize()
        return start.elapsed_time(end) * 1000 / 60

    times = [(measure(ref), measure(test)) for _ in range(5)]
    return dict(
        batch=n,
        cases=cases,
        triton_us=statistics.median(p[0] for p in times),
        fi_us=statistics.median(p[1] for p in times),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batches", nargs="+", type=int, default=[14, 16])
    args = parser.parse_args()
    if min(args.batches) < 6:
        parser.error("Use at least six sequences to cover all accepted lengths.")
    torch.manual_seed(20261214)
    with torch.cuda.stream(torch.cuda.Stream()):
        results = [check(i) for i in args.batches]
    print(json.dumps(results, indent=2))
    for result in results:
        for case in result["cases"]:
            assert case["conv_equal"] and case["null_equal"], case
            assert case["out"]["rel"] < 1e-3 and case["ssm"]["rel"] < 1e-3, case


if __name__ == "__main__":
    main()
