"""Late-branch guidance: the weak copy skips every block before the branch and restarts from the stream saved there."""

import torch

from shared import blocks as B


def mix(normal, weak, w):
    return normal + w * (normal - weak)


def sample(run) -> None:
    got = run.learned
    if not got or "w" not in got:
        raise ValueError("Late-branch guidance: the request carries no strength (it is drawn on your computer when the run "
                         "is sent; this request came from elsewhere).")
    w, branch, learn = float(got["w"]), int(got["branch"]), bool(got.get("learn"))
    n = B.block_count(run.model)
    if not 0 < branch < n:
        raise ValueError(f"Late-branch guidance: block {branch} is not a branch point of this model (1-{n - 1}).")
    state = run.hooks.state
    live = {"want": False, "weak": False, "saved": None, "acted": 0, "effect": 0.0}

    def block(inner, i, x):
        if live["weak"]:
            if i < branch:
                return x                                      # shared with the normal pass: nothing to compute again
            if i == branch:
                return live["saved"].clone()                  # a copy: the tail adds its residuals into its input in place
            return inner(x)
        if i == branch and live["want"]:
            live["saved"] = x.clone()                         # BEFORE the block writes into it
        return inner(x)

    def model_call(call, x, sigma, *rest):
        if state.probing or w <= 0.0 or state.step >= state.steps - 1:
            return call(x, sigma, *rest)
        live["want"] = True
        try:
            normal = call(x, sigma, *rest)
        finally:
            live["want"] = False
        if live["saved"] is None:
            return normal
        live["weak"], state.probing = True, True
        try:
            weak = call(x, sigma, *rest)
        finally:
            live["weak"], state.probing, live["saved"] = False, False, None
        video, rebuild = state.video_of(normal)
        weak_video = state.video_of(weak)[0]
        push = w * (video - weak_video)
        live["acted"] += 1
        live["effect"] = max(live["effect"], float(push.float().norm() / video.float().norm().clamp(min=1e-8)))
        return rebuild((video + push).to(video.dtype))

    run.hooks.add("block", block)
    run.hooks.add("model_call", model_call)

    def report(i, x, denoised):
        if i + 1 < state.steps:
            return
        if learn and live["acted"]:
            run.capture("e", torch.tensor(live["effect"]))
        if w <= 0:
            run.note("strength 0: nothing to do")
        elif not live["acted"]:
            run.note("changed nothing: the run is too short, or the branch block never ran")
        else:
            run.note(f"{live['acted']} step(s) pushed from a weak copy that skips blocks before {branch}")

    run.hooks.add("step_after", report)
