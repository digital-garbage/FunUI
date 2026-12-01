"""Taste slider: two extra model calls with the words nudged toward and away from taste; the picture moves by the difference."""

import torch

from backend.sampling import prompt_taste as T
from shared.gates import late_half

STEP = 0.15                 # the nudge, as a fraction of a word row's size


def sample(run) -> None:
    got = run.learned
    if not got or "rows" not in got:
        raise ValueError("Taste slider: the request carries no rated prompts (they are sent from your computer with the run; "
                         "this request came from elsewhere).")
    eta = float(run.settings.get("strength", 1.0))
    taste = T.Taste(run, got["rows"], bool(run.settings.get("similar")))
    state = run.hooks.state
    live = {"sign": 0.0, "nudge": None, "acted": 0}

    def edit(embeds):
        words, _d = taste.look(embeds)                                  # keeps the run's pooled words beside its rating
        if not live["sign"] or live["nudge"] is None:
            return embeds
        return embeds + live["sign"] * live["nudge"].to(embeds.dtype) * words.view(1, -1, 1).to(embeds.dtype)

    run.hooks.text_edits.append(edit)

    def model_call(call, x, sigma, *rest):
        base = call(x, sigma, *rest)
        if state.probing or taste.words is None:
            return base
        amount = eta * late_half(state.step, state.steps)
        d = taste.d
        embeds = run.values.get("prompt")
        if d is None or amount == 0.0 or embeds is None or d.numel() != embeds.shape[-1]:
            return base
        words = taste.words.to(embeds.device)
        size = torch.linalg.vector_norm(embeds[:, words].float(), dim=-1).mean()
        live["nudge"] = d.to(embeds.device) * STEP * size
        state.probing = True                                           # the perturbed-text passes are not the clip's own forward: measurements stand aside
        try:
            live["sign"] = 1.0
            plus = state.video_of(call(x, sigma, *rest))[0]
            live["sign"] = -1.0
            minus = state.video_of(call(x, sigma, *rest))[0]
        finally:
            live["sign"], state.probing = 0.0, False
        video, rebuild = state.video_of(base)
        live["acted"] += 1
        return rebuild((video + (plus - minus) * amount).to(video.dtype))

    run.hooks.add("model_call", model_call)

    def report(i, x, denoised):
        if i + 1 < state.steps:
            return
        if eta == 0:
            run.note("strength 0: learning only")
        elif taste.d is None:
            run.note(f"nothing steered: {taste.how}")
        elif not live["acted"]:
            run.note("nothing steered this run: the schedule is too short for the late-step gate to open")
        else:
            run.note(f"eta {eta:g} on {live['acted']} step(s)")

    run.hooks.add("step_after", report)
