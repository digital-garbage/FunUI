"""What the Sol-Attn2 kernels compute, in plain PyTorch, for machines without the card they need."""

import torch

from engine.modules.sla.sol_attn2 import kernels


def attention(q, k, v, beta, prefix=0, **_):
    """The kernels' choice of blocks and their answer, without the 4-bit rounding."""
    (_, tq, h, d), tk = q.shape, k.shape[1]
    assert q.dtype == k.dtype == v.dtype == torch.bfloat16 and all(t.is_contiguous() for t in (q, k, v))
    nq, nb = -(-tq // 128), -(-tk // 64)
    mean = lambda x, size: torch.stack([part.float().mean(0) for part in x[0].split(size)], 1)      # [H, blocks, D]
    score = mean(q, 128) @ mean(k, 64).mT
    kept = score > score.mean(-1, keepdim=True) + beta * score.std(-1, keepdim=True, unbiased=False)
    block, row = torch.arange(nb), torch.arange(nq)[:, None] * 2
    kept |= (block < -(-prefix // 64)) | ((block >= row - 1) & (block <= row + 2))
    padded = torch.nn.functional.pad(kept, (0, -nb % 32)).reshape(h, nq, -1, 32).long()
    words = (padded << torch.arange(32)).sum(-1)
    words = torch.where(words >= 2 ** 31, words - 2 ** 32, words).to(torch.int32)
    return kernels.reference(q, k, v, words).to(torch.bfloat16).contiguous(), words
