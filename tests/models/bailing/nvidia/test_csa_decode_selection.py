# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest
import torch

from vllm.model_executor.layers.quantization.utils.fp8_utils import (
    per_token_group_quant_fp8,
)
from vllm.models.bailing_v3.nvidia.ops.csa import _hadamard, csa_select_tokens
from vllm.models.bailing_v3.nvidia.ops.csa_decode import (
    hadamard_quant_128,
    select_decode_indices,
)
from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda()
    or not current_platform.is_device_capability_family(100),
    reason="Ling CSA Blackwell fast path",
)


def test_hadamard_quant_matches_two_stage_reference():
    torch.manual_seed(42)
    x = torch.randn(17, 32, 128, device="cuda", dtype=torch.bfloat16)
    x[0] = 0
    rotated = _hadamard(x)
    ref, scales = per_token_group_quant_fp8(
        rotated.reshape(-1, 128), 128, eps=1e-4, use_ue8m0=True
    )
    q, s = hadamard_quant_128(x)
    assert torch.equal(q.view(torch.uint8), ref.view(torch.uint8).reshape(q.shape))
    assert torch.equal(s, scales.reshape(s.shape))


@pytest.mark.parametrize("blocks", [577, 16384])
def test_decode_indices_replay(blocks):
    torch.manual_seed(42)
    prompt = torch.tensor([0, 256, 2047, 2048, 2051, 2052, 2308], device="cuda")
    position = prompt - 1
    valid = prompt > 0
    scores = torch.randn(len(prompt), blocks, device="cuda").round_()
    scores[:, ::3] = -0.0
    out = torch.full((len(prompt), 2176), -1, device="cuda", dtype=torch.int32)
    select_decode_indices(scores, position, valid, out, 4, 2048)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        select_decode_indices(scores, position, valid, out, 4, 2048)
    for lengths in (prompt, prompt.flip(0)):
        position.copy_(lengths - 1)
        valid.copy_(lengths > 0)
        graph.replay()
        ref = csa_select_tokens(scores, lengths, 4, 2048)
        assert torch.equal(out[:, :2051], ref)
        assert torch.all(out[:, 2051:] == -1)
