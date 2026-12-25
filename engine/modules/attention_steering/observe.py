"""Read-only local attention comparisons, never fed back into the sampler."""
import torch
from torch.nn import functional as F

from . import TRIALS, logit_limit


@torch.no_grad()
def compare(q, k, v, layout, prompt, temporal, adjust):
    # Keep all keys, sampling only heads and queries. Bound even the math
    # fallback's score matrix to ~8M entries. Keep at least two queries.
    budget = (1 << 23) // ((len(TRIALS) + 2) * q.size(2))
    head_count = min(q.size(1), 4 if budget >= 16 else 2)
    count = min(12, budget // head_count)
    if count < 2 or q.shape != v.shape:
        return None
    spans = {kind: (a, b) for a, b, kind in layout.segments}
    t, u = spans["text"]
    a, b = spans["video"]
    stride = (b-a) // layout.signature[1]
    heads = slice(None, None, (q.size(1)+head_count-1)//head_count)
    q, k, v = (z[:1, heads] for z in (q, k, v))
    rows = slice(a+stride, b, (b-a-stride+count-1)//count)
    prev = slice(a, b-stride, rows.step)
    x = q[:, :, rows]
    scale = q.size(-1)**.5
    p = (k[:, :, t:u].mean(2, True, dtype=torch.float32)
         - k[:, :, a:b].mean(2, True, dtype=torch.float32)) / scale
    d = (k[:, :, prev].float() - k[:, :, rows].float()) / scale
    limits = x.new_tensor([logit_limit(*pair) for pair in ((prompt, temporal), *TRIALS)], dtype=torch.float32)
    cap = limits[:, None, None, None] * scale / torch.linalg.vector_norm(k, dim=-1, dtype=torch.float32).amax(2, keepdim=True).unsqueeze(-1).clamp_min(1e-8)
    # Batch candidates on the query axis, sharing K and V.
    targets = x.new_tensor(((prompt, temporal), *TRIALS), dtype=torch.float32)
    r, s = targets.T.reshape(2, -1, 1, 1, 1)
    variants = adjust(x, d, p, p.square().sum(-1, True), cap, r, s)
    queries = torch.cat((x, variants.transpose(0, 1).reshape(1, x.size(1), -1, x.size(-1))), 2)
    try:
        out = F.scaled_dot_product_attention(queries, k, v).float()
    except (RuntimeError, NotImplementedError):
        # An unavailable diagnostic kernel must not disable the user's provider.
        return None
    out = out.reshape(x.size(1), -1, x.size(2), x.size(3)).transpose(0, 1)
    base, paths = out[:1], out[1:]
    # Response magnitude and signed projections relative to the unmodified
    # query. These are measurements, not labels for the four rating axes.
    delta = (paths - base) / base.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    def project(direction):
        return (delta * F.normalize(direction, dim=-1)).sum(-1).mean((1, 2))
    return torch.stack((delta.norm(dim=-1).mean((1, 2)),
                        project(v[:, :, prev].float() - v[:, :, rows].float()),
                        project(v[:, :, t:u].mean(2, True, dtype=torch.float32) - base),
                        project(base - base.mean(2, True))), 1)
