"""Velocity bias on the structure step: the input picture turns toward the liked clips' motion, its size kept."""

import torch
import torch.nn.functional as F

from backend.sampling.prompt_taste import pooled_words, unpack, words_of

TARGET = 0.90               # the structure step, as a share of the starting noise
WINDOW = 0.065              # how near a step has to be to count as it (v4)
USE_SIM = 0.5               # a prompt this alike counts as "the same kind" (v4 RESCUE_USE_SIM)
STEP_CAP = 0.30             # v4: the rotation is capped at 0.30 x strength of |x|, never over 0.95


def structure_step(sigmas, step):
    """Whether `step` is THE structure step: the one nearest 90% of the starting noise, if any is within the window."""
    top = float(sigmas[0])
    if top <= 0 or len(sigmas) < 2:
        return False
    ratios = [float(s) / top for s in sigmas[:-1]]
    nearest = min(range(len(ratios)), key=lambda i: abs(ratios[i] - TARGET))
    return step == nearest and abs(ratios[nearest] - TARGET) <= WINDOW


def reference(liked, shape, sig, nearest):
    """-> (direction | None, how it was chosen) from the liked clips of this shape."""
    fits = [r for r in liked if tuple(r["v"].shape) == tuple(shape)]
    if not liked:
        return None, "nothing liked banked yet"
    if not fits:
        return None, f"{len(liked)} liked clip(s) banked, none at this clip's size"
    if nearest and sig is not None:
        best, best_cos = None, USE_SIM
        for r in fits:
            s = r.get("sig")
            if s is not None and s.shape == sig.shape:
                cos = float(F.cosine_similarity(s.float(), sig.float(), dim=0))
                if cos >= best_cos:
                    best, best_cos = r, cos
        if best is not None:
            return best["v"].float(), f"the nearest of {len(fits)} liked clip(s)"
    return torch.stack([r["v"].float() for r in fits]).mean(0), f"the average of {len(fits)} liked clip(s)"


def rotate(x, direction, strength, ratio):
    """`x` turned toward `direction`, size kept: the push is capped at STEP_CAP x strength of |x| (never over 0.95), fades with
    the step's noise ratio, and the result is renormalised to |x|."""
    decay = max(0.0, min(1.0, ratio / TARGET))
    eff = max(0.0, min(3.0, float(strength))) * decay
    if eff <= 0.0:
        return x
    direction = direction.to(device=x.device, dtype=x.dtype)
    delta = direction * eff
    x_norm = x.detach().float().norm().clamp_min(1e-8)
    cap = x_norm * min(0.95, STEP_CAP * eff)
    d_norm = delta.detach().float().norm().clamp_min(1e-8)
    if d_norm > cap:
        delta = delta * (cap / d_norm).to(x.dtype)
    biased = x + delta
    return biased * (x_norm / biased.detach().float().norm().clamp_min(1e-8)).to(x.dtype)


def sample(run) -> None:
    got = run.learned
    if not got or "liked" not in got:
        raise ValueError("Velocity bias: the request carries no liked clips (they are sent from your computer with the run; "
                         "this request came from elsewhere).")
    strength = max(0.0, min(3.0, float(run.settings.get("strength", 0.15))))
    nearest = bool(run.settings.get("nearest"))
    liked = [{"v": unpack(e["v"]), "sig": unpack(e["sig"]) if "sig" in e else None} for e in got["liked"]]
    state = run.hooks.state
    live = {"sigmas": None, "hit": False, "applied": None}

    def model_call(call, x, sigma, *rest):
        if state.sigmas is not None and live["sigmas"] is None:
            live["sigmas"] = state.sigmas.detach().float().cpu()          # the final schedule, after every module's own change to it
        if state.probing or live["sigmas"] is None or not structure_step(live["sigmas"], state.step):
            return call(x, sigma, *rest)
        live["hit"] = True
        video_in, rebuild = state.video_of(x)
        embeds = run.values.get("prompt")
        sig = pooled_words(embeds, words_of(state, int(embeds.shape[1]))) if embeds is not None else None
        now = float(sigma.max()) if hasattr(sigma, "max") else float(sigma)
        direction, how = reference(liked, video_in[0].shape, sig, nearest) if strength > 0 else (None, "")
        run_x = x
        if direction is not None:
            run_x = rebuild(rotate(video_in, direction.unsqueeze(0), strength, now / float(live["sigmas"][0])))
            live["applied"] = how
        elif strength > 0:
            live["applied"] = "not applied: " + reference(liked, video_in[0].shape, sig, nearest)[1]
        out = call(run_x, sigma, *rest)
        moved = (state.video_of(run_x)[0].float() - state.video_of(out)[0].float()) / max(now, 1e-6)       # where the model moves the picture
        run.capture("v", moved[0].detach().half().cpu())
        if sig is not None:
            run.capture("sig", sig.half())
        return out

    run.hooks.add("model_call", model_call)

    def report(i, x, denoised):
        if i + 1 < state.steps:
            return
        if not live["hit"]:
            run.note("did nothing this run: no step of this schedule is near 90% of the starting noise, so there was no structure step to bias or learn from")
        elif strength <= 0:
            run.note("strength 0: learning only")
        else:
            run.note(live["applied"] if live["applied"] and live["applied"].startswith("not") else f"applied: {live['applied']}")

    run.hooks.add("step_after", report)
