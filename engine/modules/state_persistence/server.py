"""Detect local A -> stable B -> abrupt A reversals in H3 attention.

Time here is the generated latent grid. Streaming samples a separate history at the middle step.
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


class History:
    """One tracked previous appearance per patch, independent of stream length.
    The tail joins tracks across seams. The last attention answer supplies a
    donor when the next chunk has no overlapping video of its own.
    """
    def __init__(self, spec=None):
        self.spec = spec
        self.tail = self.anchor = self.answer = None
        self.chunk = -1

    def follow(self, x, prev, valid, adjacent, abrupt, confidence, area):
        # An older appearance can remain relevant for arbitrarily many chunks.
        # Break the chain on a lost match or a cut, even if the same view returns.
        start = len(self.tail) if self.tail is not None else 1
        anchor = self.anchor if self.anchor is not None else torch.zeros_like(x[:area])
        for t in range(start, len(x) // area):
            part = slice(t * area, (t + 1) * area)
            at = prev[part]
            prior = anchor.index_select(0, at - (t - 1) * area)
            aligned = valid[part]
            same = ((x[part] * prior).sum(-1) - .72).div(.23).clamp(0., 1.)
            recalled = torch.where(abrupt[part] & aligned, same, 0.)
            confidence[part] = torch.maximum(confidence[part], recalled)
            # Remember what changed, rather than copying a fixed opening frame.
            changed = adjacent[part] < .60
            anchor = torch.where(changed[:, None], x.index_select(0, at), prior)
            anchor = torch.where(aligned[:, None], anchor, 0.)
        self.anchor = anchor


def reversals(features, height, width, history=None):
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
    if history is not None:
        history.follow(x, prev, valid, adjacent, abrupt, confidence, area)
    # Carry a correction through a short run of the same reversal only.
    # Always read the original pre-reversal answer, never a corrected one.
    source = prev
    for _ in range(2):
        carry = torch.where(valid & (adjacent > .80), confidence[prev] * .65, 0.)
        source = torch.where(carry > confidence, source[prev], source)
        confidence = torch.maximum(confidence, carry)
    return source, confidence


@torch.no_grad()
def persist(answer, v, layout, strength, history=None, prefix=0):
    """Return (result, affected patches, examined patches). Keep the provider's dtype."""
    shape = getattr(layout, "signature", None)
    if not shape or len(shape) != 5 or answer.ndim != 4 or answer.shape != v.shape or v.shape[0] != 1:
        return answer, 0, 0
    _, frames, h, w, _ = shape
    h, w = h // 2, w // 2
    a, b = next(((lo, hi) for lo, hi, kind in layout.segments if kind == "video"), (0, 0))
    if (frames < (5 if history is None else 2) or min(h, w) < 3 or not 0 <= prefix < frames
            or b - a != frames * h * w or not 0 <= a < b <= v.shape[2]):
        return answer, 0, 0
    # Sample at most four heads and sixteen channels per head. Avoid widening the whole sequence.
    small = v[0, ::(v.size(1) + 3) // 4, a:b, ::(v.size(3) + 15) // 16]
    features = small.transpose(0, 1).reshape(frames, h * w, -1)
    area = h * w
    donor = None
    if history is None:
        source, confidence = reversals(features, h, w)
    else:
        # Use a single timeline: the clean overlap repeats the tail of the
        # preceding chunk and must not add another observation of that state.
        donor = history.answer
        if history.tail is not None:
            features = torch.cat((history.tail, features[prefix:]))
        source, confidence = reversals(features, h, w, history)
        history.tail = features[-5:].detach().clone()
        history.answer = None if prefix else answer[:, :, b - area:b].detach().clone()
        offset = (len(features) - frames) * area
        source = source[offset:] - offset
        confidence = confidence[offset:].clone()
        # Sources earlier than the retained answer cannot be reconstructed.
        confidence[source < (-area if donor is not None and not prefix else 0)] = 0
    if prefix:
        confidence[:prefix * area] = 0
    examined = (frames - prefix) * area
    at = (confidence > 0).nonzero().flatten()
    if not at.numel():
        return answer, 0, examined
    out = answer.clone()
    # Bound temporary storage even if many patches switch at once.
    for dest in at.split(512):
        old = answer.index_select(2, dest + a)
        src = source[dest]
        recent = answer.index_select(2, src.clamp_min(0) + a)
        if donor is not None and not prefix:
            previous = donor.index_select(2, src.remainder(area))
            recent = torch.where((src < 0).view(1, 1, -1, 1), previous, recent)
        amount = (strength * confidence[dest]).to(old.dtype).view(1, 1, -1, 1)
        out.index_copy_(2, dest + a, torch.lerp(old, recent, amount))
    return out, at.numel(), examined


def sample(run):
    state = run.hooks.state
    depth = block_count(run.model)
    blocks = {depth // 3, depth // 2}
    changed = examined = 0
    reported = disabled = False
    values = getattr(run, "values", None)
    histories = {}
    chunks = 0

    def attention(call, q, k, v, info):
        nonlocal changed, examined, chunks, disabled
        out = call(q, k, v, info)
        if (disabled or state.probing or state.steps < 3 or state.step == state.steps - 1
                or state.step < max(1, state.steps * 3 // 8) or info.get("block_index") not in blocks):
            return out
        strength = .08 if state.step == state.steps - 2 else .16
        try:
            chunk = values.get("stream_chunk") if values is not None else None
            layout = info.get("layout")
            history = None
            prefix = 0
            if chunk is not None:
                index, overlap, fresh = chunk
                signature = getattr(layout, "signature", None)
                if signature and signature[1] == overlap + fresh and not getattr(layout, "full_t", None):
                    prefix = overlap
                else:
                    chunk = None
                if chunk is not None and state.step == state.steps // 2:
                    key = info["block_index"]
                    spec = (signature[2:4], v.device, v.dtype, v.shape[1], v.shape[-1], state.steps)
                    old = histories.get(key)
                    if old is None or old.chunk != index:  # only one update for a repeated evaluation
                        consecutive = old is not None and old.chunk == index - 1 and old.spec == spec
                        history = old if consecutive else History(spec)
                        history.chunk = index
                        histories[key] = history
                        chunks = max(chunks, index + 1)
            out, count, total = persist(out, v, layout, strength, history, prefix)
        except torch.OutOfMemoryError:
            # The provider already succeeded. Its output has not been modified.
            disabled = True
            histories.clear()
            run.note("State persistence stopped: not enough memory. Keeping the original attention for the rest of this run.")
            return out
        changed += count
        examined += total
        return out

    def report(i, x, denoised):
        if values is not None and (values.get("stream_chunk") is not None or values.get("streaming") is not None):
            return
        if i == state.steps - 1:
            finish()

    def finish():
        nonlocal reported
        histories.clear()
        if reported or disabled or not (examined or state.steps):
            return
        reported = True
        if examined:
            scope = f" in {chunks} streaming chunks" if chunks else ""
            run.note(f"State persistence: blended {changed} of {examined} video patches across sampled blocks and steps{scope}")
        else:
            run.note("State persistence skipped: needs a full video grid of at least five latent frames and three sampling steps")

    if values is not None:
        values["finish_persistence"] = finish
    run.hooks.add("attention", attention)
    run.hooks.add("step_after", report)
