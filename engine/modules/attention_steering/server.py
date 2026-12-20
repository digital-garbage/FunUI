"""Joint video query adjustment. The selected provider still computes attention."""
import torch

from shared.blocks import block_count
from . import START


def steer(q, k, layout, prompt, temporal):
    if q.ndim != 4 or q.shape != k.shape or not (prompt or temporal):
        return q
    spans = {kind: (a, b) for a, b, kind in getattr(layout, "segments", ())}
    signature = getattr(layout, "signature", ())
    if len(signature) != 5 or "text" not in spans or "video" not in spans:
        return q
    t, u = spans["text"]
    a, b = spans["video"]
    frames = signature[1]
    if frames < 2 or not 0 <= t < u <= a < b <= q.shape[2] or (b-a) % frames:
        return q

    # Work after RoPE. The two contrasts are mean text vs mean video logits,
    # and previous vs current logits at the same spatial token. Accumulate
    # centroids in float32 without widening the entire sequence.
    stride = (b-a) // frames
    scale = q.size(-1) ** .5
    p = (k[:, :, t:u].mean(2, True, dtype=torch.float32)
         - k[:, :, a:b].mean(2, True, dtype=torch.float32)) / scale
    pp = p.square().sum(-1, keepdim=True)
    key_norm = torch.linalg.vector_norm(k, dim=-1, dtype=torch.float32).amax(2, keepdim=True).unsqueeze(-1)
    cap = .25 * scale / key_norm.clamp_min(1e-8)
    out = q.clone()
    # Limit temporary float tensors to about a million elements apiece.
    chunk = max(1, (1 << 20) // (q.shape[0] * q.shape[1] * q.shape[3]))
    for start in range(a + stride, b, chunk):
        end = min(b, start + chunk)
        x = q[:, :, start:end].float()
        d = (k[:, :, start-stride:end-stride].float() - k[:, :, start:end].float()) / scale
        # Minimum-norm joint solution. Skip ill-conditioned rows instead of
        # trading one slider against the other.
        dd = d.square().sum(-1, keepdim=True)
        pd = (p*d).sum(-1, keepdim=True)
        det = pp*dd - pd.square()
        delta = ((prompt*dd - temporal*pd)*p + (temporal*pp - prompt*pd)*d) / det.clamp_min(1e-12)
        candidate = (x + delta).to(q.dtype)
        actual = candidate.float() - x
        # Check after rounding to the provider's precision. Cauchy-Schwarz
        # bounds the change of any one scaled dot product by 0.25.
        tol = .2 * max(abs(prompt), abs(temporal))
        ok = ((det > 1e-4*pp*dd) & (actual.norm(dim=-1, keepdim=True) <= cap)
              & (((actual*p).sum(-1, keepdim=True) - prompt).abs() <= tol)
              & (((actual*d).sum(-1, keepdim=True) - temporal).abs() <= tol))
        out[:, :, start:end] = torch.where(ok, candidate, q[:, :, start:end])
    return out


def sample(run):
    state = run.hooks.state
    last = block_count(run.model) - 1
    learned = run.learned or {}
    prompt = float(learned.get("prompt", START[0]))
    temporal = float(learned.get("temporal", START[1]))
    if not (abs(prompt) <= .06 and abs(temporal) <= .06):
        raise ValueError("Attention steering amounts must be within ±0.06.")
    if not (prompt or temporal):
        run.note("Both attention adjustments are zero.")
        return
    changed = []

    def attention(call, q, k, v, info):
        if (not state.probing and state.steps > 0 and state.step == state.steps - 1
                and last >= 0 and info.get("block_index") == last):
            updated = steer(q, k, info.get("layout"), prompt, temporal)
            if updated is not q:
                changed.append((updated != q).any())
            q = updated
        return call(q, k, v, info)

    def report(i, x, denoised):
        if i == state.steps - 1:
            if any(changed):
                run.capture("focus", torch.tensor([prompt, temporal], device="cpu"))
            else:
                run.note("Attention steering skipped. No eligible video queries changed.")

    run.hooks.add("attention", attention)
    run.hooks.add("step_after", report)
