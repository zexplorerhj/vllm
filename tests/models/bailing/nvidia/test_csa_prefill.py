# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest
import torch

from vllm.models.bailing_v3.nvidia.ops import csa_prefill as prefill
from vllm.models.bailing_v3.nvidia.ops.csa import (
    csa_block_scores,
    csa_select_tokens,
)
from vllm.platforms import current_platform
from vllm.utils.deep_gemm import is_deep_gemm_supported

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda()
    or not current_platform.is_device_capability_family(100)
    or not is_deep_gemm_supported(),
    reason="Ling CSA SM100 FP32 MQA prefill",
)


@pytest.mark.parametrize(
    "prefix,rows,ties",
    [
        (0, 3, True),
        (9, 131, False),
        (2043, 29, True),
        (2048, 17, False),
        (4101, 133, True),
        (40959, 481, False),
        (81919, 249, True),
        (262132, 12, False),
    ],
)
def test_prefill_selection(prefix, rows, ties, monkeypatch):
    torch.manual_seed(987)
    page_size, ratio, budget = 64, 4, 2048
    blocks = (prefix + rows) // ratio
    pages = (blocks + page_size - 1) // page_size
    table = torch.randperm(pages, device="cuda") + 1
    cache = torch.empty(
        (pages + 1, page_size, 1, 132), device="cuda", dtype=torch.uint8
    )
    # Construct the reference in logical order, then scatter whole pages. The
    # reference never reads the paged cache through the candidate's gather.
    shape = (pages, page_size, 1)
    if ties:
        values = torch.randint(-3, 4, (*shape, 128), device="cuda")
        query = torch.randint(-3, 4, (rows, 32, 128), device="cuda")
        weights = torch.randint(-5, 6, (rows, 32), device="cuda").float()
    else:
        values = torch.randn(*shape, 128, device="cuda") * 24
        query = torch.randn(rows, 32, 128, device="cuda") * 24
        weights = torch.randn(rows, 32, device="cuda").bfloat16().float()
    values = values.to(torch.float8_e4m3fn)
    query = query.to(torch.float8_e4m3fn)
    scales = 2.0 ** torch.randint(-3, 4, (*shape, 1), device="cuda")
    cache[table] = torch.cat((values.view(torch.uint8), scales.view(torch.uint8)), -1)
    k = values.reshape(-1, 128)[:blocks]
    scale = scales.flatten()[:blocks]
    native_score = prefill.fp8_fp4_mqa_logits

    def checked_score(*args, **kwargs):
        logits = native_score(*args, **kwargs)
        assert logits.dtype == torch.float32
        assert logits.untyped_storage().nbytes() <= 16 << 20
        return logits

    monkeypatch.setattr(prefill, "fp8_fp4_mqa_logits", checked_score)
    if ties:
        weights[::2].zero_()
    # Guard the row offset and storage outside the indexer's logical width.
    out = torch.full((rows + 2, 2176), -99, device="cuda", dtype=torch.int32)
    prefill.csa_prefill_indices(
        query, weights, cache, table, page_size, prefix, ratio, budget, out[1:-1]
    )
    for lo in range(0, rows, 11):
        hi = min(lo + 11, rows)
        logits = (
            csa_block_scores(query[lo:hi], k, weights[lo:hi]) * scale
            if blocks
            else torch.empty((hi - lo, 0), device="cuda")
        )
        visible = torch.arange(prefix + lo + 1, prefix + hi + 1, device="cuda")
        expected = csa_select_tokens(logits, visible, ratio, budget)
        torch.testing.assert_close(
            out[1 + lo : 1 + hi, :2051], expected, rtol=0, atol=0
        )
    assert (out[[0, -1]] == -99).all() and (out[1:-1, 2051:] == -99).all()


def test_group32_prefill_cutoff():
    from vllm.models.bailing_v3.nvidia.ops.csa import (
        pack_csa_scales,
        store_csa_index_keys,
    )

    # Each head scores two competing blocks. Choose powers of two so the
    # dot product and the comparison at the cutoff are exact.
    with torch.device("cuda"):
        table = torch.arange(9, 0, -1)
        cache = torch.zeros(10, 64, 1, 132, dtype=torch.uint8)
        ids = torch.arange(513)
        k = torch.zeros(513, 128)
        k[:511, 0] = 16
        k[511, 32] = 1
        k[512, 64] = 1
        ks = torch.ones(513, 4)
        ks[511, 1] = 4
        ks[512, 2] = 2
        store_csa_index_keys(
            cache,
            table[ids // 64] * 64 + ids % 64,
            k.to(torch.float8_e4m3fn),
            pack_csa_scales(ks),
        )
        q = torch.ones(4, 32, 128).to(torch.float8_e4m3fn)
        qs = torch.ones(4, 32, 4)
        qs[1::2, :, 2] = 4
        out = torch.full((4, 2176), -1, dtype=torch.int32)
        prefill.csa_prefill_indices(
            q,
            torch.ones(4, 32),
            cache,
            table,
            64,
            2051,
            4,
            2048,
            out,
            q_scales=pack_csa_scales(qs),
        )
        for i, row in enumerate(out):
            start = 2048 if i % 2 else 2044
            assert row[2044:2048].tolist() == list(range(start, start + 4))
            assert row[2048 : 2048 + i].tolist() == list(range(2052, 2052 + i))
