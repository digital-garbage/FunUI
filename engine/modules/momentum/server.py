"""Momentum on the model's answer: the step's direction is blended toward a running average of earlier directions."""


def blend(x, out, sigma, ema, decay, strength):
    """(new answer, new memory) for one step on a video tensor. The direction is d = (x - answer) / sigma; the
    answer is rebuilt from d blended toward the memory."""
    d = ((x - out) / max(sigma, 1e-6)).detach()
    ema = d if ema is None else decay * ema + (1.0 - decay) * d
    mixed = d + strength * (ema - d)
    return x - sigma * mixed, ema


def sample(run) -> None:
    s = run.settings
    strength = max(0.0, min(1.0, float(s.get("strength", 0.5))))
    decay = max(0.0, min(0.999, float(s.get("decay", 0.5))))
    below = float(s.get("below_sigma", 0.975))
    if strength <= 0.0:
        run.note("strength 0: nothing to do")
        return
    state = run.hooks.state
    live = {"ema": None, "step": -1}

    def model_call(call, x, sigma, *rest):
        out = call(x, sigma, *rest)
        if state.probing:
            return out
        if state.step <= live["step"]:
            live["ema"] = None                           # the schedule restarted: a new pass
        live["step"] = state.step
        seen_out, seen_in = state.video_of(out), state.video_of(x)
        video, rebuild = seen_out
        now = float(sigma.max()) if hasattr(sigma, "max") else float(sigma)
        ema = live["ema"]
        if ema is not None and ema.shape != video.shape:
            ema = None
        new, live["ema"] = blend(seen_in[0].float(), video.float(), now, ema, decay, strength if now < below else 0.0)   # the memory always accumulates, so the window opens on real history
        if now >= below or state.step >= state.steps - 1:
            return out
        return rebuild(new.to(video.dtype))

    run.hooks.add("model_call", model_call)
    run.note(f"strength {strength:g}, memory {decay:g}, from noise level {below:g}")
