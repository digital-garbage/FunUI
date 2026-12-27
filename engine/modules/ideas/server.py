"""Adds the ideas once, before sampling, and notes how the video looks at them so that ratings find what caused a fault."""
import torch

from . import associations, idea_votes
from ..attention_steering import correction

BLOCK = 25                       # one fixed place keeps the measurements of different clips comparable


def looked_at(q, k, text, video, shape, ideas, saved):
    """Record how strongly each of 4 x 4 regions of the video looks at each added idea. Changes nothing. ideas: [(first, last + 1)] of their rows."""
    a, b = video
    frames, h, w = shape
    h, w = h//2, w//2
    ideas = [(text[0]+i, text[0]+j) for i, j in ideas[:idea_votes.ROOM]]
    if not ideas or min(h, w) < 4 or b-a != frames*h*w or ideas[-1][1] > text[1]:
        return
    mean = q[0, :, a:b].reshape(q.size(1), frames, h, w, -1).mean(1, dtype=torch.float32)
    cells = torch.stack([mean[:, y*h//4:(y+1)*h//4, x*w//4:(x+1)*w//4].mean((1, 2)) for y in range(4) for x in range(4)], 1) / q.size(-1)**.5
    seen = torch.stack([(cells @ k[0, :, i:j].float().transpose(-1, -2)).amax(-1).mean(0) for i, j in ideas])
    out = seen.new_zeros(idea_votes.ROOM, 16)
    out[:len(ideas)] = seen
    saved["ideas_at_v1"] = out.half()


def sample(run):
    values, state = getattr(run, "values", None) or {}, run.hooks.state
    lost = {int(k) for k in (run.learned or {}).get("words") or ()}
    words = correction.spans(values, lost)                       # before a prompt made of ideas may take the place of these words
    seen, failed, reported = {}, False, False

    def prepare_ideas():
        try:
            associations.add(run)
        except Exception as exc:                         # noqa: BLE001 -- the clip is worth more than its ideas
            run.note(f"Ideas: none added, it stopped with an error ({type(exc).__name__}: {str(exc)[:200]})")

    if "streaming" in values and callable(values.get("reader")):
        values["prepare_ideas"] = prepare_ideas
    else:
        prepare_ideas()

    def attention(call, q, k, v, info):
        nonlocal failed
        if info.get("layout") is not None and info.get("block_index") == BLOCK and not (seen or failed or state.probing) and state.steps > 0 and state.step == state.steps // 2:
            try:
                look(q, k, v, info.get("layout"))
            except Exception as exc:                     # noqa: BLE001 -- the clip is worth more than the measurement
                failed = True
                run.note(f"Ideas: how the video looks at them was not measured ({type(exc).__name__}: {str(exc)[:200]})")
        return call(q, k, v, info)

    def look(q, k, v, layout):
        if not correction.compatible(q, k, v, layout):
            return
        spans = {kind: (a, b) for a, b, kind in layout.segments}
        tags = values.get("steered_tags", values.get("text_tags"))
        if tags is None or spans["text"][1] - spans["text"][0] != tags.numel():
            return
        if values.get("own_prompt", True):
            correction.measure(q, k, spans["text"], spans["video"], words, seen)
        other_text = values.get("prompt_dropped") or "prompt_turn" in values          # the text read now is the ideas' own
        if not values.get("prompt_turn") and (values.get("own_prompt", True) or other_text and "ideas_added" in values):
            looked_at(q, k, spans["text"], spans["video"], layout.signature[1:4], values.get("idea_rows") or [], seen)

    def report(i, x, denoised):
        nonlocal reported
        if reported or i != state.steps - 1:
            return
        reported = True
        embeds = values.get("prompt") if values.get("plain_prompt") is None else values["plain_prompt"]
        if not values.get("timed_opening") and torch.is_tensor(embeds) and embeds.ndim >= 2:
            pooled = embeds.reshape(-1, embeds.shape[-1]).mean(0, dtype=torch.float32).half().cpu()
            if torch.isfinite(pooled).all():
                run.capture("cond", pooled)
        for name, tensor in seen.items():
            run.capture(name, tensor)

    run.hooks.add("attention", attention)
    run.hooks.add("step_after", report)
