"""Detect local A -> stable B -> abrupt A reversals in the clip H3 is making, and keep B.

The clean clip predicted by the step before says what each patch looks like. The
attention values inside the blocks are too restless for that: there, one patch of a
calm scene hardly resembles itself a frame later. What counts as calm or as a change
is measured on the clip itself. Time is the generated latent grid.

A patch that falls back gets the look it just had, in the noisy clip the next step
starts from. The model then fits it into the picture.
"""

from typing import NamedTuple

import torch
import torch.nn.functional as F

SUDDEN = 2.6                     # a change this many times larger than the patch's usual one is abrupt
CALM = 3.                        # and the frames before it moved at most this many times the clip's usual step
AGAIN = 2.                       # the older look is this near, in usual steps
NEARER = .65                     # and nearer than the look just left: the correction begins at this share of the change
FADE = .9                        # how much of a correction goes on from one latent frame to the next
FLOOR = .05                      # the smallest usual step, as a share of the clip's contrast, for clips that stand still
WINDOW = 7                       # patches around one that say where it was a frame earlier; wide, so a changed object does not lose its own track


def patches(video):
    """[1, C, T, H, W] -> [T, patches, C * 4], each frame without its mean. The mean jumps with the frame's place in a block of five, not with the scene."""
    _, c, t, h, w = video.shape
    h, w = h // 2, w // 2
    x = video[0, :, :, :h * 2, :w * 2].float().reshape(c, t, h, 2, w, 2).permute(1, 2, 4, 0, 3, 5).reshape(t, h * w, c * 4)
    return x - x.mean(1, keepdim=True)


def _apart(a, b, contrast):
    return (a - b).square().mean(-1) / contrast


def _tracks(x, height, width, contrast):
    """One link per patch to the previous latent frame, by how well its surroundings match."""
    frames, area, _ = x.shape
    site = torch.arange(area, device=x.device)
    y, x_pos = site // width, site % width
    best = match = None
    for dy, dx in ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
        other = (y + dy).clamp(0, height - 1) * width + (x_pos + dx).clamp(0, width - 1)
        miss = _apart(x[1:], x[:-1].index_select(1, other), contrast).clamp_max(2.)
        miss = F.avg_pool2d(miss.view(-1, 1, height, width), WINDOW, 1, WINDOW // 2, count_include_pad=False).flatten(1)
        if best is None:
            best, match = miss, site.expand_as(miss)
            continue
        move = miss < best * .93 - 1e-6
        match, best = torch.where(move, other, match), torch.where(move, miss, best)
    # Break tracks at scene cuts and uncertain matches. Links never wrap around a border.
    good = (best < 1.) & (best.median(1, keepdim=True).values < 1.)
    prior = match + torch.arange(frames - 1, device=x.device)[:, None] * area
    return torch.cat((site, prior.flatten())), F.pad(good.flatten(), (area, 0), value=False)


def _nearer(old, moved, usual):
    """0 to 1: how much nearer the older look is than the one just left."""
    near = (NEARER - old / moved.clamp_min(1e-6)).div(NEARER / 2).clamp(0., 1.)
    return torch.where(old < AGAIN * usual, near, 0.)


class History(NamedTuple):
    """What a stream keeps of its finished chunks, however long it gets: the last frames, and one earlier appearance per patch."""
    tail: torch.Tensor           # [T, patches, C]
    anchor: torch.Tensor         # [patches, C]
    known: torch.Tensor          # [patches], whether there is an earlier appearance


def reversals(x, height, width, history=None):
    """x: patches(), after history.tail where there is a history.
    -> (the patch whose look each one should keep, how strongly from 0 to 1, the next history)."""
    frames, area, _ = x.shape
    contrast = x.square().mean().clamp_min(1e-12)
    prev, valid = _tracks(x, height, width, contrast)
    x = x.flatten(0, 1)
    moved = _apart(x, x.index_select(0, prev), contrast)
    linked = moved[area:][valid[area:]]
    step = linked.median().clamp_min(FLOOR) if linked.numel() else moved.new_tensor(float("inf"))
    two = prev[prev]
    usual = ((moved[prev] + moved[two]) / 2).clamp_min(step)
    abrupt = valid & (moved > SUDDEN * usual) & (moved[prev] < CALM * step) & (moved[two] < CALM * step)
    abrupt[:3 * area] = False
    # Widespread changes are more likely to be a transition than a local mistake.
    abrupt &= (moved.view(frames, area).median(1).values < 2 * step).repeat_interleave(area)
    past, path = prev, valid
    confidence = torch.zeros_like(moved)
    # A failed link anywhere along a path invalidates that older observation.
    if abrupt.any():
        for lag in range(2, frames):
            path = path & valid[past]
            past = prev[past]
            if lag >= 4:
                left = _apart(x.index_select(0, prev), x.index_select(0, past), contrast) > SUDDEN * usual
                again = _nearer(_apart(x, x.index_select(0, past), contrast), moved, usual)
                confidence = torch.maximum(confidence, torch.where(abrupt & path & left, again, 0.))
    # An older appearance can remain relevant for arbitrarily many chunks.
    # Break the chain on a lost match or a cut, even if the same view returns.
    start = len(history.tail) if history is not None else 1
    anchor, known = history[1:] if history is not None else (torch.zeros_like(x[:area]), torch.zeros_like(valid[:area]))
    source = prev.clone()
    for t in range(1, frames):
        part = slice(t * area, (t + 1) * area)
        at, aligned = prev[part], valid[part]
        if t >= start:
            before = at - (t - 1) * area
            older, had = anchor.index_select(0, before), known.index_select(0, before)
            again = _nearer(_apart(x[part], older, contrast), moved[part], usual[part])
            confidence[part] = torch.maximum(confidence[part], torch.where(abrupt[part] & aligned & had, again, 0.))
            # Remember what changed, rather than copying a fixed opening frame.
            changed = moved[part] > SUDDEN * usual[part]
            anchor, known = torch.where(changed[:, None], x.index_select(0, at), older), aligned & (changed | had)
        # The look stays for as long as the patch would have kept the old one.
        carry = torch.where(aligned & (moved[part] < CALM * step), confidence[at] * FADE, 0.)
        source[part] = torch.where(carry > confidence[part], source[at], source[part])
        confidence[part] = torch.maximum(confidence[part], carry)
    return source, confidence, History(x.view(frames, area, -1)[-5:].clone(), anchor, known)


@torch.no_grad()
def look(video, history=None, prefix=0):
    """video: the clean clip [1, C, T, H, W]. -> (the change to it, None for none, how many patches it touches, the next history).
    prefix: frames at the start that repeat the end of the chunk before; they are read once and never changed."""
    _, c, frames, height, width = video.shape
    h, w = height // 2, width // 2
    own = patches(video)
    # One timeline: the overlap must not add another observation of the same state.
    x = own if history is None else torch.cat((history.tail, own[prefix:]))
    source, confidence, following = reversals(x, h, w, history)
    new = (frames - prefix) * h * w
    confidence = confidence[-new:]
    at = (confidence > 0).nonzero().flatten()
    if not at.numel():
        return None, 0, following
    x = x.flatten(0, 1)
    fresh = x[-new:]
    change = torch.zeros_like(own).flatten(0, 1)
    change[at + prefix * h * w] = (x.index_select(0, source[-new:][at]) - fresh[at]) * confidence[at, None]
    out = torch.zeros_like(video)
    out[0, :, :, :h * 2, :w * 2] = change.view(frames, h, w, c, 2, 2).permute(3, 0, 1, 4, 2, 5).reshape(c, frames, h * 2, w * 2).to(video.dtype)
    return out, at.numel(), following


def sample(run):
    state = run.hooks.state
    values = getattr(run, "values", None)
    seen = history = None                                # the clean clip of the step before, and what a stream keeps of its finished chunks
    last = -1                                            # the chunk history ends with
    touched = examined = chunks = 0
    reported = disabled = False

    def chunk():
        """-> (number of the chunk, its overlap, all its frames), None for a video made in one piece."""
        got = values.get("stream_chunk") if values is not None else None
        return None if got is None else (got[0], got[1], got[1] + got[2])

    def readable(video, frames):
        return video.ndim == 5 and video.shape[0] == 1 and video.shape[2] >= frames and min(video.shape[3:]) >= 6

    def remembered(now, video):
        """The history and overlap that hold for this chunk."""
        if now is None or now[2] != video.shape[2] or now[1] >= now[2]:
            return None, 0
        fits = history is not None and last == now[0] - 1 and history.anchor.shape[0] == (video.shape[3] // 2) * (video.shape[4] // 2)
        return (history, now[1]) if fits else (None, 0 if now[0] == 0 else now[1])

    def stop():
        # The step goes on with the clip as it was.
        nonlocal disabled, seen, history
        disabled, seen, history = True, None, None
        run.note("State persistence stopped: not enough memory. The rest of this run goes on without it.")

    def correct(i, sigma, x):
        nonlocal touched, examined
        if disabled or seen is None or state.steps < 3 or not max(1, state.steps * 3 // 8) <= state.step < state.steps - 1:
            return None
        video, rebuild = state.video_of(x)
        if video.shape != seen.shape:                    # another stage of the run, at another size
            return None
        try:
            held, prefix = remembered(chunk(), seen)
            if not readable(seen, 5 if held is None else 2):
                return None
            change, count, _ = look(seen, held, prefix)
            examined += (seen.shape[2] - prefix) * (seen.shape[3] // 2) * (seen.shape[4] // 2)
            touched += count
            if change is None:
                return None
            return rebuild(video + change.to(device=video.device, dtype=video.dtype) * (1 - float(sigma)))
        except torch.OutOfMemoryError:
            stop()

    def report(i, x, denoised):
        nonlocal seen, history, last, chunks
        now, final = chunk(), state.step == state.steps - 1
        if not disabled:
            seen = state.video_of(denoised)[0].detach()
            if final and now is not None:
                chunks = max(chunks, now[0] + 1)
                try:
                    held, prefix = remembered(now, seen)
                    history = look(seen, held, prefix)[2] if readable(seen, 2) and now[2] == seen.shape[2] else None
                    last = now[0]
                except torch.OutOfMemoryError:
                    stop()
            if final:
                seen = None
        if final and now is None and (values is None or values.get("streaming") is None):
            finish()

    def finish():
        nonlocal reported, seen, history
        seen = history = None
        if reported or disabled or not (examined or state.steps):
            return
        reported = True
        if examined:
            scope = f" in {chunks} streaming chunks" if chunks else ""
            run.note(f"State persistence: kept the newer look in {touched} of {examined} video patches across the watched steps{scope}")
        else:
            run.note("State persistence skipped: needs a full video grid of at least five latent frames and three sampling steps")

    if values is not None:
        values["finish_persistence"] = finish
    run.hooks.add("step_before", correct)
    run.hooks.add("step_after", report)
