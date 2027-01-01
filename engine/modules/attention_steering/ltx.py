"""Steering for LTX, which has a layer of its own for each thing H3's blocks do together.

A lever is a kind of layer and what is changed there: the prompt (how much the picture takes from its text layer), the previous frame
(how strongly the picture's own attention looks at the same place one frame earlier) and the sound (how much the picture takes from the
sound). Each has one amount per quarter of the blocks. Structure is the attention of one
block made to count for more: what it adds to the picture over leaving every place as it is. The attention itself stays with whatever computes it.
"""
import base64

import numpy as np
import torch

from . import FORCED, GROUPS, LEVERS, LTX_RANGES, STRUCTURE_BLOCK, fast, forced

LAYERS = {"video_text": "prompt", "video_self": "previous", "audio_to_video": "sound"}
AT_ONCE = 1 << 24          # numbers widened to float32 together
NUDGE = .015               # how far the prompt's rows move toward what liked prompts share, of their own length


def toward_previous(q, k, frames, amount, tokens=None):
    """`q` changed as little as it takes to add `amount` to each token's score of the same place one frame earlier over its own.
    `tokens`: how many of them are the video, when pictures pinned to it ride behind; those stay as they are."""
    tokens = tokens or q.shape[2]
    per, scale = tokens // frames, q.shape[-1] ** .5
    if frames < 2 or per * frames != tokens:
        return q
    longest = torch.linalg.vector_norm(k, dim=-1, dtype=torch.float32).amax(2)[..., None, None] / scale

    def plain():
        out = q.clone()
        chunk = max(1, AT_ONCE // (q.shape[0] * q.shape[1] * q.shape[3]))
        for start in range(per, tokens, chunk):
            end = min(tokens, start + chunk)
            d = (k[:, :, start-per:end-per].float() - k[:, :, start:end].float()) / scale
            length = torch.linalg.vector_norm(d, dim=-1, keepdim=True)
            # Two frames that look the same leave nothing to tell apart: no other score may move by more than twice the amount.
            size = (1 / length.clamp_min(1e-8)).minimum(2 / longest.clamp_min(1e-8))
            out[:, :, start:end] = (q[:, :, start:end].float() + amount * size * d / length.clamp_min(1e-8)).to(q.dtype)
        return (out,)

    def kernel():
        from . import kernels
        return (kernels.previous(q, k, tokens, per, longest, amount),)

    return fast.run("LTX", q, kernel if fast.usable(q, k) else None, plain)[0]


def amounts_of(run):
    """([levers, groups] amounts, whether they are forced)."""
    pushed = forced.amounts(run.settings, FORCED)
    if pushed:
        return np.repeat(np.array(pushed)[:, None], GROUPS, 1), True
    given = np.asarray((run.learned or {}).get("amounts", np.zeros((len(LEVERS), GROUPS))), dtype=float)
    low, high = np.array([LTX_RANGES[name] for name in LEVERS]).T[:, :, None]
    if given.shape != (len(LEVERS), GROUPS) or not ((low <= given) & (given <= high)).all():
        raise ValueError(f"Attention steering amounts must be within {LTX_RANGES}.")
    return given, False


def nudge(values, packed, width):
    """Move the picture's half of the prompt's rows toward what liked prompts share. The sound's half stays: it does not survive a push."""
    x = values.get("steered_prompt", values.get("prompt"))
    if not packed or not torch.is_tensor(x) or not width or width > x.shape[-1]:
        return False
    way = torch.from_numpy(np.frombuffer(base64.b64decode(packed), dtype="<f2").astype(np.float32))
    if way.numel() != width or not torch.isfinite(way).all() or way.norm() < 1e-6:
        return False
    out = x.clone()
    half = out[..., :width].float()
    out[..., :width] = (half + NUDGE * half.norm(dim=-1, keepdim=True) * (way / way.norm()).to(half.device)).to(x.dtype)
    values["steered_prompt"] = out
    return True


def sample(run):
    values, state = run.values, run.hooks.state
    amounts, force = amounts_of(run)
    said = ", ".join(f"{name} " + "/".join(f"{x:+.3f}" for x in row) for name, row in zip(LEVERS, amounts))
    said = f"{'forced strength, ' if force else ''}{said} from the first quarter of the blocks to the last"
    moved = not force and nudge(values, (run.learned or {}).get("direction"), values.get("picture_width"))
    if not (amounts.any() or moved):
        run.note(f"Steering skipped, {said}, every amount is zero")
        return
    used, before = dict.fromkeys(LEVERS, 0), fast.RAN.copy()
    failed, reported = None, False

    def attention(call, q, k, v, info):
        nonlocal failed
        lever, block, blocks = LAYERS.get(info.get("kind")), info.get("block_index"), info.get("blocks")
        if lever is None or failed is not None or state.probing and not state.suggesting or not blocks:
            return call(q, k, v, info)
        group = min(GROUPS - 1, block * GROUPS // blocks)
        amount = float(amounts[LEVERS.index(lever), group])
        if lever != "previous":
            used[lever] += bool(amount)
            return call(q, k, v, info) * (1 + amount) if amount else call(q, k, v, info)
        hold = float(amounts[LEVERS.index("structure"), group]) if block == min(STRUCTURE_BLOCK, blocks - 1) else 0.
        if hold:
            used["structure"] += 1
            plain = call

            def call(q, k, v, info):
                return torch.lerp(v, plain(q, k, v, info), 1 + hold)
        if not amount:
            return call(q, k, v, info)
        try:
            pulled = toward_previous(q, k, info["frames"], amount, info.get("video_tokens"))
            used[lever] += pulled is not q
        except Exception as exc:                 # noqa: BLE001 -- the clip is worth more than the steering
            failed = f"{type(exc).__name__}: {str(exc)[:200]}"
            run.note(f"Steering skipped, it stopped with an error: the rest of this clip runs without it and it is not learned from ({failed})")
            return call(q, k, v, info)
        return call(pulled, k, v, info)

    def report(i, x, denoised):
        nonlocal reported
        if reported or failed is not None or i != state.steps - 1:
            return
        reported = True
        ran = np.array([used[name] > 0 for name in LEVERS])
        if not (ran.any() or moved):
            run.note(f"Steering skipped, {said}, no layer to steer was met")
            return
        run.note(f"Steering applied, {said}; layers changed: {', '.join(f'{name} {n}' for name, n in used.items())}{fast.said(before)}"
                 f"{'; prompt moved toward liked prompts' if moved else ''}{'. Nothing is learned from this clip.' if force else ''}")
        if force:
            return
        dropped = bool(values.get("prompt_dropped"))
        embeds = values.get("chunk_prompt" if dropped else "prompt")
        if torch.is_tensor(embeds) and embeds.ndim >= 2:
            pooled = embeds.reshape(-1, embeds.shape[-1]).mean(0, dtype=torch.float32).half().cpu()
            if torch.isfinite(pooled).all():
                run.capture("told_cond_v1" if dropped else "cond", pooled)
        if dropped:
            from core.terms import signature
            run.capture("prompt_dropped_v1", torch.ones(1, dtype=torch.uint8))
            run.capture("terms_v1", torch.from_numpy(signature(values.get("ideas_told", "")).astype("int64")))
        run.capture("picture_width_v1", torch.tensor([values.get("picture_width") or 0], dtype=torch.long))
        run.capture("focus", torch.tensor(np.where(ran[:, None], amounts, 0.), dtype=torch.float32))

    run.hooks.add("attention", attention)
    run.hooks.add("step_after", report)
