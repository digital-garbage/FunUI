"""Verify local changes at the provider input after conversion to its dtype."""
import hashlib
import re

import torch

from . import idea_votes


def compatible(q, k, v, layout):
    signature = getattr(layout, "signature", None)
    if not signature or len(signature) != 5 or q.ndim != 4 or q.shape != k.shape or q.shape != v.shape:
        return False
    spans = {kind: (a, b) for a, b, kind in getattr(layout, "segments", ())}
    t, u = spans.get("text", (-1, -1))
    a, b = spans.get("video", (-1, -1))
    return signature[1] >= 2 and 0 <= t < u <= a < b <= q.size(2) and (b-a) % signature[1] == 0


def spans(values, targets, positions=None):
    if not values.get("prompt_offsets") or values.get("text_tags") is None:
        return []
    placed = values["prompt_offsets"]()
    if not placed:
        return []
    base, offsets = placed
    tags = values["text_tags"].cpu().tolist()
    found = {}
    for match in re.finditer(r"[^\W\d_]+", values["spoken"]):
        word = match[0].casefold()
        key = int.from_bytes(hashlib.blake2b(word.encode(), digest_size=7).digest(), "big")
        if key not in targets and (len(word) < 3 or word in {"shot", "the", "and", "for", "with", "from"}):
            continue
        found.setdefault(key, []).append([base+j for j, (a, b) in enumerate(offsets)
                                        if match.start() < b <= match.end() and tags[base+j] == 1])
    selected = []
    for key, occurrences in found.items():
        index, count = (positions or {}).get(str(key), (0, 1))
        copies = index if isinstance(index, list) else [index]
        if count == len(occurrences) and all(0 <= i < count for i in copies):
            tokens = sorted({t for i in copies for t in occurrences[i]})
            if tokens:
                selected.append((key, tokens))
    return sorted(selected, key=lambda item: item[0] not in targets)[:64]


def sampled(q, video):
    # A fixed sample of at most 128 video queries, and its scaled mean.
    a, b = video
    sample = q[:, :, a:b:max(1, (b-a+127)//128)].float()
    return sample, sample.mean(2, keepdim=True) / q.size(-1)**.5


def measure(q, k, text, video, words, saved):
    """Record the mean video-to-token logit of each word. Changes nothing."""
    start, end = text
    valid = [(key, indices) for key, indices in words if start+max(indices) < end]
    if not valid:
        return
    _, mean = sampled(q, video)
    indices = [start+idx[-1] for _, idx in valid]
    scores = (k[:, :, indices].float()*mean).sum(-1).mean((0, 1))
    ids = torch.zeros(64, dtype=torch.long, device="cpu")
    ids[:len(valid)] = torch.tensor([key for key, _ in valid], device="cpu")
    saved["terms_k1"] = ids
    saved["scores_k1"] = torch.nn.functional.pad(scores, (0, 64-len(valid)))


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


def reinforce(q, k, text, video, tokens):
    """Raise the marked words' keys. Returns the keys and how many head-token pairs changed."""
    start, end = text
    chosen = [start+j for j in tokens if start+j < end]
    if not chosen:
        return k, None
    sample, mean = sampled(q, video)
    old = k[:, :, chosen].float()
    delta = .06 * mean / mean.square().sum(-1, keepdim=True).clamp_min(1e-8)
    peak = torch.linalg.vector_norm(q, dim=-1, dtype=torch.float32).amax(2, keepdim=True)
    budget = .25*q.size(-1)**.5 / peak.clamp_min(1e-8)
    delta = delta * (.85*budget / delta.norm(dim=-1).clamp_min(1e-8)).clamp_max(1).unsqueeze(-1)
    proposed = (old+delta).to(k.dtype)
    actual = proposed.float()-old
    shift = (actual*mean).sum(-1)
    # Bound even unsampled video queries for these keys.
    expected = (delta*mean).sum(-1)
    accepted = (shift > .8*expected) & (shift <= 1.2*expected) & (actual.norm(dim=-1) <= budget)
    # Check the selected group's softmax share against all competing keys.
    # Sample a few video queries and stream the denominator in bounded chunks.
    probe = sample[:, :, ::max(1, (sample.size(2)+7)//8)] / q.size(-1)**.5
    changed = torch.where(accepted.unsqueeze(-1), proposed.float(), old)
    before = probe @ old.transpose(-1, -2)
    after = probe @ changed.transpose(-1, -2)
    other = torch.full_like(before[..., 0], -torch.inf)
    width = max(1, (1 << 21) // (k.size(0)*k.size(1)*k.size(3)))
    for offset in range(0, k.size(2), width):
        scores = probe @ k[:, :, offset:offset+width].float().transpose(-1, -2)
        marked = [j-offset for j in chosen if offset <= j < offset+width]
        if marked:
            scores[..., marked] = -torch.inf
        other = torch.logaddexp(other, torch.logsumexp(scores, dim=-1))
    # Reject the whole head if one selected token wins at another's expense.
    # Dropping individual updates would change the denominator we just tested.
    def shares(logits):
        total = torch.logaddexp(logits.logsumexp(-1), other)
        return (logits-total.unsqueeze(-1)).exp().mean(-2)

    gain = shares(after)-shares(before)
    accepted = accepted & (gain > 0).all(-1, keepdim=True)
    out = k.clone()
    out[:, :, chosen] = torch.where(accepted.unsqueeze(-1), proposed, old.to(k.dtype))
    return out, accepted.sum()


def suppress(v, video, shape, plan, saved):
    a, b = video
    frames, h, w = shape
    h, w = h//2, w//2
    if min(h, w) < 4 or b-a != frames*h*w:
        return v
    # Keep one head in its native channel basis. Observe the same block and
    # phase on each run, before making this run's intervention.
    grid = v[0, 0, a:b].reshape(frames, h, w, -1)
    mean = grid.mean(0, dtype=torch.float32)
    cells = [mean[y*h//4:(y+1)*h//4, x*w//4:(x+1)*w//4].mean((0, 1))
             for y in range(4) for x in range(4)]
    saved["cells_v1"] = torch.stack(cells).half()
    cell = plan.get("cell")
    if type(cell) is not int or not 0 <= cell < 16 or len(plan.get("direction", [])) != v.shape[-1]:
        return v
    y, x = divmod(cell, 4)
    region = (slice(None), slice(y*h//4, (y+1)*h//4), slice(x*w//4, (x+1)*w//4))
    old = grid[region].float()
    d = torch.nn.functional.normalize(v.new_tensor(plan["direction"], dtype=torch.float32), dim=0)
    amount = .025 * old.norm(dim=-1, keepdim=True)
    candidate = (old + amount*d).to(v.dtype)
    delta = candidate.float()-old
    shift = (delta*d).sum(-1, keepdim=True)
    ok = (shift > .8*amount) & (delta.norm(dim=-1, keepdim=True) <= 1.2*amount)
    # If this region already resembles approved examples, leave it alone.
    if "preferred" in plan:
        similarity = torch.nn.functional.normalize(cells[cell], dim=0) @ d
        ok = ok & (similarity < float(plan["preferred"]))
    saved["suppressed"] = ok.sum()
    out = v.clone()
    out[0, 0, a:b].view_as(grid)[region] = torch.where(ok, candidate, old.to(v.dtype))
    return out
