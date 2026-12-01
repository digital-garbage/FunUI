"""Randomizer on the attention hook: the query of the chosen blocks is divided by a temperature."""

from shared import blocks as B


def sample(run) -> None:
    amount = float(run.settings.get("amount", 0.0))
    if amount == 0.0:
        run.note("amount 0: nothing to do")
        return
    n = B.block_count(run.model)
    chosen, problems = B.parse_blocks(run.settings.get("blocks"), n)
    for problem in problems:
        run.note(f"ignored {problem}")
    if not chosen:
        raise ValueError(f"Randomizer: no usable blocks in {run.settings.get('blocks')!r}, so nothing would change.")
    state, temperature = run.hooks.state, max(1.0 + amount, 0.05)     # the slider keeps it above zero; the clamp is for API callers
    wanted = set(chosen)

    def attention(call, q, k, v, info):
        block = info.get("block_index")
        if block not in wanted or state.probing:
            return call(q, k, v, info)
        t = max(1.0 + B.mapped(state, "attention", block, temperature - 1.0, chosen), 0.05)
        return call(q / t, k, v, info)

    run.hooks.add("attention", attention)
    run.note(f"{temperature:g}x ({'sharper' if amount < 0 else 'looser'}) at blocks {B.ranges(chosen)}")
