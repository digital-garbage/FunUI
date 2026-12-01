"""Taste prompt nudge: each model call reads the words moved a little along the learned direction."""

from backend.sampling import prompt_taste as T
from shared.gates import late_half


def sample(run) -> None:
    got = run.learned
    if not got or "rows" not in got:
        raise ValueError("Taste prompt nudge: the request carries no rated prompts (they are sent from your computer with the run; "
                         "this request came from elsewhere).")
    strength = max(0.0, min(0.1, float(run.settings.get("strength", 0.02))))
    taste = T.Taste(run, got["rows"], bool(run.settings.get("similar")))
    state = run.hooks.state
    live = {"acted": 0}

    def edit(embeds):
        words, d = taste.look(embeds)
        amount = strength * late_half(state.step, state.steps)
        if d is None or amount <= 0.0 or state.probing:
            return embeds
        if d.numel() != embeds.shape[-1]:
            return embeds                                           # taught on another model's text width
        live["acted"] += 1
        return embeds + (d.to(embeds.device) * amount).to(embeds.dtype) * words.view(1, -1, 1).to(embeds.dtype)

    run.hooks.text_edits.append(edit)

    def report(i, x, denoised):
        if i + 1 < state.steps:
            return
        if strength <= 0:
            run.note("strength 0: learning only")
        elif taste.d is None:
            run.note(f"nothing nudged: {taste.how}")
        elif taste.d.numel() != taste.pooled.shape[-1] or not live["acted"]:
            run.note("nothing nudged this run: the schedule is too short for the late-step gate to open, or the direction was taught on another model")
        else:
            run.note(f"strength {strength:g}: nudged the words on {live['acted']} call(s)")

    run.hooks.add("step_after", report)
