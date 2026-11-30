"""Sharpness on the model's answer: x0 += amount/2 * (x0 - the previous step's sharpened x0), late steps only."""


def sample(run) -> None:
    amount, last = float(run.settings.get("amount", 0.3)), float(run.settings.get("last_part", 0.35))
    if amount <= 0.0:
        run.note("amount 0: nothing to do")
        return
    state = run.hooks.state
    seen = {}                                   # (step, sharpened video) of the call before

    def model_call(call, x, sigma, *rest):
        out = call(x, sigma, *rest)
        video, rebuild = state.video_of(out)
        before = seen.get("prev")
        step, total = state.step, max(1, state.steps)
        edited = (before is not None and step >= before[0] and before[1].shape == video.shape   # else nothing to compare
                  and step >= total * (1.0 - last))
        if edited:
            video = video + 0.5 * amount * (video - before[1].to(video.dtype))
        seen["prev"] = (step, video.detach())    # the sharpened answer, so the boost does not compound
        return rebuild(video) if edited else out

    run.hooks.add("model_call", model_call)
    run.note(f"amount {amount:g} on the last {last:.0%} of the steps")
