"""Decisiveness on the model's answer: the noise part of each step's picture prediction is scaled by r."""

import math
import random

import torch

S = 6.0                 # the paper's image setting is 3 (SD3); 6 makes it take hold earlier, so a few-step run feels a positive k
LOGK_MAX = 0.7          # k within ~0.5..2.0
EXPLORE = 0.1
LR = 0.5
INERT_SHARE = 0.03      # below this share of a step's input noise a push cannot be felt (simple@4, k 0.9 is ~2%)


def k_of(level):
    """Slider -10..+10 to k. Not mirrored: a loosening k bites far harder than a committing one, so -10 is 0.96 and
    +10 is 1.04, which push a 4-step run about equally. Judged by eye on a rental: 1.04 is stable, 1.06 overkill."""
    return 1.04 ** (level / 10.0) if level >= 0 else 0.96 ** (-level / 10.0)


def factor(sigma, k, s=S):
    sigma = min(max(float(sigma), 1e-6), 1.0)
    eta = ((1.0 - sigma) / sigma) ** 2
    return (eta * s * s + 1.0) / (eta * s * s / k + 1.0)


def rescale_x0(x, x0, sigma, k):
    """A rectified-flow x0 prediction at `sigma` with its noise part scaled by r."""
    a = 1.0 - float(sigma)
    if a < 1e-3 or float(sigma) < 1e-4 or k == 1.0:
        return x0
    r = factor(sigma, k)
    eps = (x - a * x0) / float(sigma)
    return (x - float(sigma) * r * eps) / a


def reach(sigmas, k, s=S):
    """The largest share of a step's input noise the push makes up (the last step is never edited)."""
    vals = [float(v) for v in sigmas]
    best = 0.0
    for i in range(len(vals) - 2):
        s0, s1 = vals[i], vals[i + 1]
        if s0 < 1e-4 or s1 < 1e-4 or 1.0 - s0 < 1e-3:
            continue
        best = max(best, s0 * abs(1.0 - factor(s0, k, s)) / (1.0 - s0) * (1.0 - s1) / s1)
    return best


def learned_logk(history):
    """Sign-ES over the rated runs, oldest first: toward a liked log k, away from a disliked."""
    m = 0.0
    for logk, reward in history:
        sign = (reward > 0) - (reward < 0)
        m += LR * sign * (logk - m)
        m = min(max(m, -LOGK_MAX), LOGK_MAX)
    return m


def sample(run) -> None:
    got = run.learned
    if not got or "mode" not in got:
        raise ValueError("Decisiveness: the request carries no setting (it is made on your computer when the run is sent; "
                         "this request came from elsewhere).")
    manual = got["mode"] == "manual"
    state = run.hooks.state
    live = {"k": k_of(float(got.get("level", 0.0))) if manual else 1.0, "acts": None, "sigmas": None, "steps": 0}

    def decide(sigmas):
        live["steps"] = len(sigmas) - 1
        if not manual:
            history = [(lk, rw) for lk, rw, st in got.get("history") or [] if int(st) == live["steps"]]   # another length pushes a different share
            centre = learned_logk(history)
            jitter = 0.0 if got.get("frozen") else random.gauss(0.0, EXPLORE)
            live["k"] = math.exp(min(max(centre + jitter, -LOGK_MAX), LOGK_MAX))
            run.note(f"learned k {math.exp(centre):.3f} from {len(history)} rating(s) at {live['steps']} steps, trying {live['k']:.3f}")
        k = live["k"]
        live["acts"] = k != 1.0 and reach(sigmas, k) >= INERT_SHARE
        if k != 1.0 and not live["acts"]:
            run.note(f"inactive: barely acts on this schedule (k {k:.3f} pushes {reach(sigmas, k):.1%} of a step's noise, "
                     f"under {INERT_SHARE:.0%}); more steps or a larger k would let it be felt" + ("" if manual else "; this run teaches nothing"))
        elif live["acts"] and not manual:
            run.capture("logk", torch.tensor(math.log(k)))
            run.capture("steps", torch.tensor(live["steps"]))

    def model_call(call, x, sigma, *rest):
        out = call(x, sigma, *rest)
        if live["acts"] is None and state.sigmas is not None:             # the final schedule, after every module's own change to it
            live["sigmas"] = state.sigmas.detach().float().cpu()
            decide(live["sigmas"])
        if state.probing or not live["acts"] or state.step >= state.steps - 1:
            return out
        video, rebuild = state.video_of(out)
        now = float(sigma.max()) if hasattr(sigma, "max") else float(sigma)
        return rebuild(rescale_x0(state.video_of(x)[0], video, now, live["k"]).to(video.dtype))

    run.hooks.add("model_call", model_call)

    def report(i, x, denoised):
        if i + 1 == state.steps and live["acts"]:
            run.note(f"k {live['k']:.3f} on {state.steps - 1} step(s)")

    run.hooks.add("step_after", report)
