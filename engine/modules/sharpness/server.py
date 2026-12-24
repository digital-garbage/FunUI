"""Extrapolation of late video predictions, either whole (Classic) or detail only (Advanced)."""

import math

import torch
import torch.nn.functional as F


def _detail(delta):
    # Treat each channel and latent frame as a separate plane. Never blur across time.
    planes = delta.reshape(-1, 1, *delta.shape[-2:])
    mean = F.avg_pool2d(planes, 3, stride=1, padding=1, count_include_pad=False)
    return delta - mean.reshape_as(delta)


def _advanced(video, detail, prior, amount):
    # Compare channel vectors per location. Equal changes score one, reversals
    # score zero. A single available difference gets a conservative half boost.
    power = detail.square().sum(1, keepdim=True)
    if prior is None:
        confidence = 0.5
    else:
        alignment = (detail * prior).sum(1, keepdim=True)
        energy = power + prior.square().sum(1, keepdim=True)
        confidence = (2 * alignment / energy.clamp_min(1e-12)).clamp(0, 1)
    # Even a consistent trend can be a fading edge. Only reinforce changes
    # aligned with spatial detail already present in the current prediction.
    base = video.float()
    current = _detail(base)
    alignment = (current * detail).sum(1, keepdim=True)
    norm = (current.square().sum(1, keepdim=True) * power).clamp_min(1e-24).sqrt()
    support = (alignment / norm).clamp(0, 1)
    # Bound the added vector to 5% of this position's prediction at maximum strength.
    limit = 0.05 * (base.square().sum(1, keepdim=True) / power.clamp_min(1e-12)).sqrt()
    gain = (support * (0.5 * confidence)).minimum(limit)
    return (base + detail * (amount * gain)).to(video.dtype)


def sample(run) -> None:
    amount, last = float(run.settings.get("amount", 0.3)), float(run.settings.get("last_part", 0.35))
    if amount <= 0.0:
        run.note("amount 0: nothing to do")
        return
    state = run.hooks.state
    advanced = run.settings.get("method") == "advanced"
    previous = prior = previous_step = None
    told, acted = [], []                       # what was said, and the steps of this clip (or chunk) that were sharpened

    def look_back(step, total):
        """After the last step: a run in which nothing was sharpened says why, once."""
        if step < total - 1 or total == 1 or told:
            return
        if not acted:
            told.append(True)
            run.note("nothing was sharpened: the last steps had no earlier prediction of the same size to compare with (Two stages needs 2 or more steps at the full size)")
        elif getattr(state, "dwd", False) and set(acted) == {total - 1}:
            told.append(True)
            run.note("only the last step was sharpened, and there the pi-H3 DWD adapter paints the picture itself: the sharpening does not show")
        acted.clear()

    def model_call(call, x, sigma, *rest):
        nonlocal previous, prior, previous_step
        out = call(x, sigma, *rest)
        if state.probing:                              # a trial start of the seed search is not part of this run
            return out
        step, total = state.step, max(1, state.steps)
        if total == 1 and not told:
            told.append(True)
            run.note("the run has one step, so there is no earlier prediction to compare with: nothing is sharpened")
        if advanced:
            start = max(1, total - math.ceil(total * last))
            # Only the primary prediction of a step advances the history. Corrector
            # evaluations and earlier steps need no buffers.
            if step == previous_step:
                return out
            if step < start - 2:
                previous = prior = previous_step = None
                return out
        video, rebuild = state.video_of(out)
        same = previous is not None and previous.shape == video.shape
        if advanced:
            detail = _detail(video.float() - previous.float()) if same and step == previous_step + 1 else None
            edited = detail is not None and step >= start
            previous = video.detach()
            if edited:
                video = _advanced(video, detail, prior, amount)
            prior = detail.detach() if detail is not None else None
        else:
            edited = same and step >= previous_step and step >= min(total - 1, total * (1.0 - last))       # the last step always counts, so a run of few steps is not skipped
            if edited:
                video = video + 0.5 * amount * (video - previous.to(video.dtype))
            previous = video.detach()
        previous_step = step
        if edited:
            acted.append(step)
        look_back(step, total)
        return rebuild(video) if edited else out

    run.hooks.add("model_call", model_call)
    run.note(f"{'Advanced' if advanced else 'Classic'}: amount {amount:g} on the last {last:.0%} of the steps")
