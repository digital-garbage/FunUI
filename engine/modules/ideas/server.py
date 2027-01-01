"""Adds the ideas once, before sampling, and notes how the video looks at them so that ratings find what caused a fault."""
import time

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


MOST = 3.                        # how far past the answer with ideas a clip may go


def past(own, other, strength):
    """Beyond the answer with ideas, in the direction they pulled. Every channel keeps the average and the spread it has in that answer, so the
    push changes what is in the picture and not its light or its contrast."""
    dims = tuple(range(2, other.ndim))
    own, other = own.float(), other.float()
    out = own + strength * (other - own)
    level, spread = other.mean(dims, keepdim=True), other.std(dims, keepdim=True)
    return (out - out.mean(dims, keepdim=True)) * (spread / out.std(dims, keepdim=True).clamp_min(1e-6)) + level


def suggest(run):
    """"Suggest beside your prompt": the first steps are answered twice on the same noisy clip, for the prompt alone and for the prompt with the
    ideas behind it, and the clip goes `strength` of the way from the first answer to the second. Every later step reads the prompt alone.
    At full strength only the second answer counts, so it is the only one made: an ordinary step that reads the ideas as well.
    Past it the picture goes further the way the ideas pulled, and the sound stays at the answer with ideas."""
    values, state = run.values, run.hooks.state
    strength = min(MOST, max(0., float(run.settings.get("beside", .75))))
    first = max(1, int(run.settings.get("beside_steps", 2)))
    live = {"moved": [], "seconds": 0., "failed": False, "alone": 0}

    def text_more(embeds):
        if not (state.suggesting or values.get("ideas_alone")):
            return None
        got = next(((given, tags) for own, given, tags in values.get("suggested", ()) if own is embeds), None)
        if got is not None and not state.suggesting:
            values["steered_tags"] = got[1]                       # what is measured in this step has to know the rows behind the prompt
        return got

    def model_call(call, x, sigma, *rest):
        if (state.probing or state.reading or state.step >= first or live["failed"] or not values.get("suggested")
                or state.negative):
            return call(x, sigma, *rest)
        if strength == 1.:
            had = {k: values[k] for k in ("steered_tags",) if k in values}
            values["ideas_alone"] = True
            try:
                live["alone"] += 1
                return call(x, sigma, *rest)
            finally:
                del values["ideas_alone"]
                values.pop("steered_tags", None)
                values.update(had)
        own = call(x, sigma, *rest)
        if own.device.type == "cuda":
            torch.cuda.synchronize(own.device)
        began = time.perf_counter()
        state.suggesting = state.probing = True
        try:
            other = call(x, sigma, *rest)
        finally:
            state.suggesting = state.probing = False
        pull = other.float() - own.float()
        if not torch.isfinite(pull).all():
            live["failed"] = True
            run.note("Ideas: the suggestion was not used, its answer was broken")
            return own
        size = lambda t: state.video_of(t)[0].float().norm()
        live["moved"].append(float(size(pull.to(own.dtype)) / size(own).clamp_min(1e-8)))
        live["seconds"] += time.perf_counter() - began
        if strength > 1.:
            video, rebuild = state.video_of(other)
            return rebuild(past(state.video_of(own)[0], video, strength).to(video.dtype))
        return (own.float() + strength * pull).to(own.dtype)

    def report(i, x, denoised):
        if i != state.steps - 1:
            return
        if live["alone"]:
            run.capture("beside_v1", torch.tensor([strength, -1.], dtype=torch.float32))          # below zero: nothing to compare with
            run.note(f"Ideas: read behind your prompt in the first {live['alone']} model call(s), strength 1.00, no extra time")
            live["alone"] = 0
        if not live["moved"]:
            return
        moved = live["moved"]
        run.capture("beside_v1", torch.tensor([strength, moved[0]], dtype=torch.float32))
        run.note(f"Ideas: suggested beside your prompt in {len(moved)} model call(s), strength {strength:.2f}, {live['seconds']:.1f} s more. With the ideas the "
                 f"clip came out {'/'.join(f'{m:.0%}' for m in moved)} different" + (", so they changed next to nothing" if max(moved) < .01 else ""))
        live.update(moved=[], seconds=0.)

    run.hooks.text_more = text_more
    run.hooks.add("model_call", model_call)
    run.hooks.add("step_after", report)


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

    settings = getattr(run, "settings", None) or {}
    beside = settings.get("use") == "beside"
    if beside and float(settings.get("beside", .75)) <= 0:       # nothing would read them, so none are picked and a rating blames none
        run.note("Ideas: none added, Suggestion strength is 0")
        return

    if "streaming" in values and callable(values.get("reader")):
        values["prepare_ideas"] = prepare_ideas
    else:
        prepare_ideas()

    if beside:
        suggest(run)

    def attention(call, q, k, v, info):
        nonlocal failed
        if beside and (state.suggesting or values.get("ideas_alone")) and info.get("block_index") == BLOCK and "ideas_at_v1" not in seen and not failed:
            try:                                         # only an answer with the ideas behind the prompt can look at them
                spans = {kind: (a, b) for a, b, kind in info["layout"].segments} if info.get("layout") is not None else None
                if spans and correction.compatible(q, k, v, info["layout"]):
                    looked_at(q, k, spans["text"], spans["video"], info["layout"].signature[1:4], values.get("idea_rows") or [], seen)
            except Exception as exc:                     # noqa: BLE001 -- the clip is worth more than the measurement
                failed = True
                run.note(f"Ideas: how the video looks at them was not measured ({type(exc).__name__}: {str(exc)[:200]})")
        if info.get("layout") is not None and info.get("block_index") == BLOCK and not (seen.keys() - {"ideas_at_v1"} if beside else seen) and not (failed or state.probing) and state.steps > 0 and state.step == state.steps // 2:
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
        if not beside and not values.get("prompt_turn") and (values.get("own_prompt", True) or other_text and "ideas_added" in values):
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
