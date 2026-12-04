"""gfx1151 paged QSA regression against an independent PyTorch reference."""

import torch

from vllm.models.qwen4_exp.amd.ops.qsa import qsa_sparse_paged_attention


def check(rows, heads, kv_heads, selected):
    torch.manual_seed(31 + rows)
    dev = "cuda"
    q = torch.randn((rows, heads, 256), device=dev, dtype=torch.bfloat16)
    k = torch.randn((8, 16, kv_heads, 256), device=dev, dtype=torch.bfloat16)
    v = torch.randn_like(k)
    table = torch.tensor([[7, 3, 6, 1, 5, 0, 4, 2]], device=dev, dtype=torch.int32)
    indices = torch.randint(0, 128, (rows, selected), device=dev, dtype=torch.int32)
    indices[:, -1] = -1
    reqs = torch.zeros(rows, device=dev, dtype=torch.int32)
    out = qsa_sparse_paged_attention(q, k, v, indices, table, reqs)
    expected = torch.empty_like(q)
    for row in range(rows):
        idx = indices[row][indices[row] >= 0].long()
        keys = (
            k[table[0, idx // 16].long(), idx % 16]
            .float()
            .repeat_interleave(heads // kv_heads, dim=1)
        )
        vals = (
            v[table[0, idx // 16].long(), idx % 16]
            .float()
            .repeat_interleave(heads // kv_heads, dim=1)
        )
        scores = torch.einsum("hd,nhd->hn", q[row].float(), keys) * (256**-0.5)
        expected[row] = torch.einsum("hn,nhd->hd", scores.softmax(-1), vals).to(q.dtype)
    torch.cuda.synchronize()
    torch.testing.assert_close(out, expected, rtol=2e-2, atol=2e-2)
    print(
        "PASS",
        rows,
        heads,
        kv_heads,
        selected,
        "max_abs",
        (out.float() - expected.float()).abs().max().item(),
        flush=True,
    )


check(1, 24, 2, 2048)
check(1, 1, 1, 16)
check(1, 4, 1, 64)
check(17, 6, 1, 128)
check(65, 6, 1, 16)

# A fully masked query must yield zeros, including padded WMMA rows.
q = torch.ones((1, 6, 256), device="cuda", dtype=torch.bfloat16)
cache = torch.ones((1, 16, 1, 256), device="cuda", dtype=torch.bfloat16)
indices = torch.full((1, 16), -1, device="cuda", dtype=torch.int32)
table = torch.zeros((1, 1), device="cuda", dtype=torch.int32)
reqs = torch.zeros((1,), device="cuda", dtype=torch.int32)
result = qsa_sparse_paged_attention(q, cache, cache, indices, table, reqs)
assert torch.count_nonzero(result).item() == 0
print("PASS all-masked selection", flush=True)
