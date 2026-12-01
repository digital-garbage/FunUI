"""Alternating prompts: the main prompt's reading of [A|B], and the steps that read only A or only B."""

from shared import blocks as B


def prepare(run) -> None:
    s = run.settings
    separate = bool(s.get("separate"))
    run.values["alternatives"] = {"main": s.get("main", "while"), "separate": separate}
    if not separate:
        return
    a, bad_a = B.parse_blocks(s.get("a_steps"), 100000)
    b, bad_b = B.parse_blocks(s.get("b_steps"), 100000)
    for p in bad_a + bad_b:
        run.note(f"ignored step entry: {p}")
    steps = {**{i - 1: 1 for i in b if i >= 1}, **{i - 1: 0 for i in a if i >= 1}}      # step index -> option; A wins an overlap
    if not steps:
        return
    state = run.hooks.state
    live = {"used": 0}

    def edit(embeds):
        if state.probing or state.pinned or state.step not in steps:
            return embeds
        options = run.values.get("options")
        got = options() if callable(options) else None
        k = steps[state.step]
        if got is None or k >= len(got) or got[k].shape != embeds.shape:
            return embeds
        live["used"] += 1
        return got[k].to(device=embeds.device, dtype=embeds.dtype)

    run.hooks.text_edits.append(edit)

    def report(i, x, denoised):
        if i + 1 == state.steps and not live["used"]:
            run.note("inactive: the prompt had no [A|B] options, or none of the steps named here is a step of this run")

    run.hooks.add("step_after", report)
    run.note(f"A on steps {s.get('a_steps') or '-'}, B on steps {s.get('b_steps') or '-'}")
