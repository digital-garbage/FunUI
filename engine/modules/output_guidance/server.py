"""Taste guidance on the model's answer: the late half of the steps moves along the judge's gradient."""

from backend.sampling import judge as J
from shared.gates import late_half

NAME = "final"


def sample(run) -> None:
    got = run.learned
    if not got or "judge" not in got:
        raise ValueError("Taste guidance: the request carries no rated clips (they are picked on your computer when the run "
                         "is sent; this request came from elsewhere).")
    strength = float(run.settings.get("strength", 0.02))
    entry = (got["judge"] or {}).get(NAME)
    judge = J.judge_from(entry) if entry and strength > 0 else None
    state = run.hooks.state
    live = {"acted": 0, "batched": False}

    def model_call(call, x, sigma, *rest):
        out = call(x, sigma, *rest)
        if state.probing:
            return out
        video, rebuild = state.video_of(out)
        if video.shape[0] != 1:
            live["batched"] = True                           # batched predictions (CFG above 1) cannot be steered honestly
            return out
        if state.step >= state.steps - 1:
            run.capture(NAME, J.describe(video.detach()), finished=True)
        amount = strength * late_half(state.step, state.steps)
        if judge is None or amount <= 0.0:
            return out
        live["acted"] += 1
        return rebuild(judge.nudge(video, amount))

    run.hooks.add("model_call", model_call)

    def report(i, x, denoised):
        if i + 1 < state.steps:
            return
        if live["batched"]:
            run.note("off this run: batched predictions (CFG above 1) can't be steered honestly")
        elif strength <= 0:
            run.note("strength 0: learning only")
        elif judge is None:
            run.note(f"learning: steers from {J.MIN_SAMPLES} rated clips with both liked and disliked")
        elif not live["acted"]:
            run.note("changed nothing: the run is too short for the late steps to open")
        else:
            run.note(f"steered {live['acted']} step(s) at strength {strength:g}")

    run.hooks.add("step_after", report)
