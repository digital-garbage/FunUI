"""Detect local A -> stable B -> abrupt A reversals in a single H3 attention call.

Time here is the generated latent grid. No state is carried between model calls.
Use sparse value channels to track patches, then blend the provider's answers
along the tracks. References, sound and text never enter the lookup table.
"""

import torch
import torch.nn.functional as F

from shared.blocks import block_count


def _tracks(x, height, width):
    """One link per patch to the previous latent frame, by its surroundings.
    Exclude the centre from the match so a disappearing object doesn't steer
    the search to a different, empty part of the scene.
    """
    frames, area, channels = x.shape
    grid = x.transpose(1, 2).reshape(frames, channels, height, width)
    ring = F.avg_pool2d(grid, 3, stride=1, padding=1, divisor_override=1) - grid
    ring = F.normalize(ring.flatten(2).transpose(1, 2), dim=-1)
    site = torch.arange(area, device=x.device)
    y, x_pos = site // width, site % width
    best = (ring[1:] * ring[:-1]).sum(-1)
    match = site.expand_as(best)
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
        other = (y + dy).clamp(0, height - 1) * width + (x_pos + dx).clamp(0, width - 1)
        score = (ring[1:] * ring[:-1].index_select(1, other)).sum(-1)
        move = score > best + .025
        match = torch.where(move, other, match)
        best = torch.where(move, score, best)
    # Break tracks at scene cuts and uncertain matches. Links never wrap around a border.
    good = (best > .55) & (best.mean(1, keepdim=True) > .5)
    prior = match + torch.arange(frames - 1, device=x.device)[:, None] * area
    return torch.cat((site, prior.flatten())), F.pad(good.flatten(), (area, 0), value=False)


def reversals(features, height, width):
    """Return the most recent stable source and a bounded confidence per latent patch."""
    frames, area, _ = features.shape
    x = F.normalize(features.float(), dim=-1)
    prev, valid = _tracks(x, height, width)
    x = x.flatten(0, 1)

    def similarity(index):
        return (x * x.index_select(0, index)).sum(-1)

    adjacent = similarity(prev)
    two = prev[prev]
    stable = (adjacent[prev] > .80) & (adjacent[two] > .80) & (similarity(prev[two]) < .70)
    abrupt = (adjacent < .60) & stable
    # Widespread changes are more likely to be a transition than a local mistake.
    abrupt &= (adjacent.view(frames, area).mean(1) > .65).repeat_interleave(area)
    # Compose links to look back 4, 8, 16 and 32 latent frames. A failed
    # link anywhere along a path invalidates that older observation.
    past, path = prev, valid
    confidence = torch.zeros_like(adjacent)
    for lag in (2, 4, 8, 16, 32):
        if lag >= frames:
            break
        path = path & path[past]
        past = past[past]
        if lag >= 4:
            same = ((similarity(past) - .72) / .23).clamp(0., 1.)
            confidence = torch.maximum(confidence, torch.where(abrupt & path, same, 0.))
    # Carry a correction through a short run of the same reversal only.
    # Always read the original pre-reversal answer, never a corrected one.
    source = prev
    for _ in range(2):
        carry = torch.where(valid & (adjacent > .80), confidence[prev] * .65, 0.)
        source = torch.where(carry > confidence, source[prev], source)
        confidence = torch.maximum(confidence, carry)
    return source, confidence


@torch.no_grad()
def persist(answer, v, layout, strength):
    """Return (result, affected patches, examined patches). Keep the provider's dtype."""
    shape = getattr(layout, "signature", None)
    if not shape or len(shape) != 5 or answer.ndim != 4 or answer.shape != v.shape or v.shape[0] != 1:
        return answer, 0, 0
    _, frames, h, w, _ = shape
    h, w = h // 2, w // 2
    a, b = next(((lo, hi) for lo, hi, kind in layout.segments if kind == "video"), (0, 0))
    if frames < 5 or min(h, w) < 3 or b - a != frames * h * w or not 0 <= a < b <= v.shape[2]:
        return answer, 0, 0
    # Sample at most four heads and sixteen channels per head. Avoid widening the whole sequence.
    small = v[0, ::(v.size(1) + 3) // 4, a:b, ::(v.size(3) + 15) // 16]
    features = small.transpose(0, 1).reshape(frames, h * w, -1)
    source, confidence = reversals(features, h, w)
    at = (confidence > 0).nonzero().flatten()
    if not at.numel():
        return answer, 0, b - a
    out = answer.clone()
    # Bound temporary storage even if many patches switch at once.
    for dest in at.split(512):
        old = answer.index_select(2, dest + a)
        recent = answer.index_select(2, source[dest] + a)
        amount = (strength * confidence[dest]).to(old.dtype).view(1, 1, -1, 1)
        out.index_copy_(2, dest + a, torch.lerp(old, recent, amount))
    return out, at.numel(), b - a


def sample(run):
    state = run.hooks.state
    depth = block_count(run.model)
    blocks = {depth // 3, depth // 2}
    changed = examined = 0
    reported = disabled = False

    def attention(call, q, k, v, info):
        nonlocal changed, examined, disabled
        out = call(q, k, v, info)
        if (disabled or state.probing or state.steps < 3 or state.step == state.steps - 1
                or state.step < max(1, state.steps * 3 // 8) or info.get("block_index") not in blocks):
            return out
        strength = .08 if state.step == state.steps - 2 else .16
        try:
            out, count, total = persist(out, v, info.get("layout"), strength)
        except torch.OutOfMemoryError:
            # The provider already succeeded. Its output has not been modified.
            disabled = True
            run.note("State persistence stopped: not enough memory. Keeping the original attention for the rest of this run.")
            return out
        changed += count
        examined += total
        return out

    def report(i, x, denoised):
        nonlocal reported
        if i != state.steps - 1 or reported or disabled:
            return
        reported = True
        if examined:
            run.note(f"State persistence: blended {changed} of {examined} video patches across sampled blocks and steps")
        else:
            run.note("State persistence skipped: needs a full video grid of at least five latent frames and three sampling steps")

    run.hooks.add("attention", attention)
    run.hooks.add("step_after", report)
