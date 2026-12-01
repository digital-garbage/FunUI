"""Early taste guidance on the model's answer: each quarter of the steps is nudged by its own judge."""

from backend.sampling import judge as J

QUARTERS = 4


def quarter(step: int, steps: int) -> int:
    return min(QUARTERS - 1, step * QUARTERS // max(1, steps))


def sample(run) -> None:
    got = run.learned
    if not got or "judge" not in got:
        raise ValueError("Early taste guidance: the request carries no rated clips (they are picked on your computer when "
                         "the run is sent; this request came from elsewhere).")
    strength = float(run.settings.get("strength", 0.02))
    judges = {}
    if strength > 0:
        for q in range(QUARTERS):
            entry = (got["judge"] or {}).get(f"q{q}")
            judge = J.judge_from(entry) if entry else None
            if judge is not None:
                judges[q] = judge
    state = run.hooks.state
    sums = {}                                              # quarter -> (sum of fingerprints, steps)
    live = {"acted": 0, "batched": False}

    def model_call(call, x, sigma, *rest):
        out = call(x, sigma, *rest)
        if state.probing:
            return out
        video, rebuild = state.video_of(out)
        if video.shape[0] != 1:
            live["batched"] = True
            return out
        q = quarter(state.step, state.steps)
        d = J.describe(video.detach())
        total, count = sums.get(q, (0, 0))
        sums[q] = (total + d, count + 1)
        run.capture(f"q{q}", (total + d) / (count + 1))     # the quarter's mean fingerprint, kept current so the capture is whole whenever the run ends
        judge = judges.get(q)
        if judge is None or state.step >= state.steps - 1:
            return out
        live["acted"] += 1
        return rebuild(judge.nudge(video, strength))

    run.hooks.add("model_call", model_call)

    def report(i, x, denoised):
        if i + 1 < state.steps:
            return
        if live["batched"]:
            run.note("off this run: batched predictions (CFG above 1) can't be steered honestly")
        elif strength <= 0:
            run.note("strength 0: learning only")
        elif not judges:
            run.note(f"learning: each quarter steers from {J.MIN_SAMPLES} rated clips with both liked and disliked")
        else:
            run.note(f"steered quarter(s) {', '.join(str(q + 1) for q in sorted(judges))}: {live['acted']} step(s) at strength {strength:g}")

    run.hooks.add("step_after", report)
