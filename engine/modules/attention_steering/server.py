"""Joint video query adjustment. The selected provider still computes attention."""
from collections import Counter

import torch

from . import MAX_RANGE, START, logit_limit, trajectory
from .observe import compare


def steer(q, k, layout, prompt, temporal, stats=None):
    def skip(reason):
        if stats is not None:
            stats["skips"][reason] += 1
        return q

    if q.ndim != 4 or q.shape != k.shape or not (prompt or temporal):
        return skip("unsupported query/key shape or zero targets")
    spans = {kind: (a, b) for a, b, kind in (getattr(layout, "segments", None) or ())}
    signature = getattr(layout, "signature", None)
    if not signature or len(signature) != 5 or "text" not in spans or "video" not in spans:
        return skip("missing text/video layout")
    t, u = spans["text"]
    a, b = spans["video"]
    frames = signature[1]
    if frames < 2:
        return skip("fewer than two latent frames")
    if not 0 <= t < u <= a < b <= q.shape[2] or (b-a) % frames:
        return skip("invalid frame layout")

    # Work after RoPE. The two contrasts are mean text vs mean video logits,
    # and previous vs current logits at the same spatial token. Accumulate
    # centroids in float32 without widening the entire sequence.
    stride = (b-a) // frames
    scale = q.size(-1) ** .5
    p = (k[:, :, t:u].mean(2, True, dtype=torch.float32)
         - k[:, :, a:b].mean(2, True, dtype=torch.float32)) / scale
    pp = p.square().sum(-1, keepdim=True)
    key_norm = torch.linalg.vector_norm(k, dim=-1, dtype=torch.float32).amax(2, keepdim=True).unsqueeze(-1)
    cap = logit_limit(prompt, temporal) * scale / key_norm.clamp_min(1e-8)
    out = q.clone()
    # Limit temporary float tensors to about a million elements apiece.
    chunk = max(1, (1 << 20) // (q.shape[0] * q.shape[1] * q.shape[3]))
    for start in range(a + stride, b, chunk):
        end = min(b, start + chunk)
        d = (k[:, :, start-stride:end-stride].float() - k[:, :, start:end].float()) / scale
        out[:, :, start:end] = adjust(q[:, :, start:end], d, p, pp, cap, prompt, temporal, stats)
    return out


def adjust(original, d, p, pp, cap, prompt, temporal, stats=None):
    x = original.float()
    # Minimum-norm joint solution. Skip ill-conditioned rows instead of
    # trading one target against the other.
    dd = d.square().sum(-1, keepdim=True)
    pd = (p*d).sum(-1, keepdim=True)
    det = pp*dd - pd.square()
    valid = (pp*dd > 1e-12) & (det > 1e-4*pp*dd)
    delta = ((prompt*dd - temporal*pd)*p + (temporal*pp - prompt*pd)*d) / torch.where(valid, det, 1.)
    candidate = (x + delta).to(original.dtype)
    actual = candidate.float() - x
    # Check after rounding to the provider's precision. Cauchy-Schwarz
    # bounds the change of any one scaled dot product by the per-trial logit limit.
    norm = actual.norm(dim=-1, keepdim=True)
    bounded = valid & (norm <= cap)
    ok = (bounded
          & (((actual*p).sum(-1, keepdim=True) - prompt).abs() <= .2*abs(prompt) + .001)
          & (((actual*d).sum(-1, keepdim=True) - temporal).abs() <= .2*abs(temporal) + .001))
    if stats is not None:
        # Reduce on-device. Never synchronize a card per head or per block.
        applied = ok & (norm > 0)
        stats["rows"].append((x.device, ok.numel(), torch.stack(
            [valid.sum(), bounded.sum(), applied.sum()])))
    return torch.where(ok, candidate, original)


def sample(run):
    state = run.hooks.state
    learned = run.learned or {}
    prompt = float(learned.get("prompt", START[0]))
    temporal = float(learned.get("temporal", START[1]))
    if not (abs(prompt) <= MAX_RANGE and abs(temporal) <= MAX_RANGE):
        raise ValueError(f"Attention steering amounts must be within ±{MAX_RANGE}.")
    targets = f"prompt {prompt:+.4f}, temporal {temporal:+.4f}"
    if not (prompt or temporal):
        run.note(f"Steering skipped, {targets}, both targets zero")
        return
    stats = {"rows": [], "skips": Counter()}
    seen, steps = set(), set()
    reported = False
    samples = {}
    grids, motion = {}, {}

    def attention(call, q, k, v, info):
        bi = info.get("block_index", -1)
        if not state.probing and state.steps > 0 and isinstance(bi, int):
            seen.add(bi)
            checkpoints = (0, state.steps // 2, state.steps - 1)
            snapshot = not reported and state.steps >= 3 and state.step in checkpoints
            if snapshot and bi in trajectory.BLOCKS and (state.step, bi) not in motion:
                layout = info.get("layout")
                key = (state.step, v.device)
                if key not in grids:
                    grids[key] = trajectory.sites(layout, v.device)
                motion[state.step, bi] = trajectory.measure(v, grids[key])
            if 10 <= bi <= 45:
                steps.add(state.step)
                original = q
                layout = info.get("layout")
                q = steer(q, k, layout, prompt, temporal, stats)
                # One read-only snapshot per phase, even with several evaluations per step.
                if snapshot and bi == 10 and state.step not in samples and original is not q:
                    samples[state.step] = compare(original, k, v, layout, prompt, temporal, adjust)
        return call(q, k, v, info)

    def report(i, x, denoised):
        nonlocal reported
        if reported or i != state.steps - 1:
            return
        reported = True
        if not stats["rows"]:
            why = ("no indexed sampling attention calls" if not seen else
                   f"no blocks in 10–45 (saw {min(seen)}–{max(seen)})")
            if stats["skips"]:
                why = ", ".join(stats["skips"])
            run.note(f"Steering skipped, {targets}, {why}")
            return
        groups = {}
        total = 0
        for device, n, counts in stats["rows"]:
            groups.setdefault(device, []).append(counts)
            total += n
        valid, bounded, changed = sum(torch.stack(parts).sum(0).cpu() for parts in groups.values()).tolist()
        status = "applied" if changed else "skipped"
        observed = sum(x is not None for x in samples.values())
        if changed and observed == 3:
            paths = torch.cat([samples[i].cpu() for i in sorted(samples)], dim=1)
            if torch.isfinite(paths).all():
                run.capture("paths_v1", paths)
            else:
                observed = 0
        tracks = sum(x is not None for x in motion.values())
        if changed and tracks:
            # Preserve depth and time labels. Zero confidence denotes an unavailable sample.
            blank = torch.zeros_like(next(x for x in motion.values() if x is not None))
            order = [(step, block) for step in (0, state.steps // 2, state.steps - 1) for block in trajectory.BLOCKS]
            track = torch.stack([motion[key] if motion.get(key) is not None else blank for key in order])
            track = track.reshape(3, len(trajectory.BLOCKS), *blank.shape).cpu()
            if torch.isfinite(track).all():
                run.capture("motion_v1", track)
            else:
                tracks = 0
        run.note(f"Steering {status}, {targets}, {changed}/{total} query rows changed ({changed/total:.1%}), "
                 f"{len(steps)}/{state.steps} steps, rejected by conditioning {total-valid}, "
                 f"cap {valid-bounded}, precision {bounded-changed}, path observations {observed}/3, "
                 f"motion samples {tracks}/18, logit limit {logit_limit(prompt, temporal):.3f}")
        if changed:
            embeds = (getattr(run, "values", None) or {}).get("prompt")
            if torch.is_tensor(embeds) and embeds.ndim >= 2:
                pooled = embeds.reshape(-1, embeds.shape[-1]).mean(0, dtype=torch.float32).half().cpu()
                if torch.isfinite(pooled).all():
                    run.capture("cond", pooled)
            run.capture("focus", torch.tensor([prompt, temporal], device="cpu"))

    run.hooks.add("attention", attention)
    run.hooks.add("step_after", report)
