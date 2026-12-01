"""Negative erase on the words the model reads: the negative's pooled direction is taken out of each positive text row."""

import torch

MODES = ("project", "subtract")
MAX_GAIN = 2.0       # how far a word may be scaled back up: without a cap a word that WAS the unwanted concept returns as amplified rounding error


def direction(embeds, tags):
    """The unit vector the negative occupies (its text rows pooled), or None."""
    t = embeds.detach().float()
    t = t[0] if t.dim() == 3 else t
    if t.dim() != 2 or t.shape[0] == 0:
        return None
    flat = tags.reshape(-1)
    if int(flat.numel()) == t.shape[0]:
        idx = (flat == 1).nonzero(as_tuple=False).reshape(-1)
        if idx.numel():
            t = t.index_select(0, idx.to(t.device))
    v = t.mean(dim=0)
    n = float(v.norm())
    return v / n if n and n == n else None


def erase(embeds, tags, unit, strength, mode="project", renorm=True):
    """`embeds` with `unit` taken out of its text rows; the same tensor when nothing can be done."""
    if unit is None or not strength:
        return embeds
    out = embeds.detach().float().clone()
    squeeze = out.dim() == 3
    work = out[0] if squeeze else out
    if work.dim() != 2 or work.shape[-1] != int(unit.shape[-1]):
        return embeds
    u = unit.to(device=work.device, dtype=work.dtype)
    flat = tags.reshape(-1)
    idx = (flat == 1).nonzero(as_tuple=False).reshape(-1) if int(flat.numel()) == work.shape[0] else None
    if idx is not None and not idx.numel():
        idx = None
    rows = work if idx is None else work.index_select(0, idx.to(work.device))
    before = rows.norm(dim=-1, keepdim=True)
    if mode == "subtract":
        rows = rows - float(strength) * before * u
    else:
        rows = rows - float(strength) * (rows @ u).unsqueeze(-1) * u
    if renorm:
        rows = rows * (before / rows.norm(dim=-1, keepdim=True).clamp_min(1e-12)).clamp(max=MAX_GAIN)
    if not bool(torch.isfinite(rows).all()):
        return embeds                                       # never hand a non-finite conditioning on
    work = rows if idx is None else work.index_copy(0, idx.to(work.device), rows)
    return (work.unsqueeze(0) if squeeze else work).to(dtype=embeds.dtype, device=embeds.device)


def sample(run) -> None:
    strength = max(0.0, min(2.0, float(run.settings.get("strength", 1.0))))
    mode = run.settings.get("mode", "project")
    if mode not in MODES:
        raise ValueError(f"Negative erase has no mode {mode!r}.")
    if strength <= 0.0:
        run.note("strength 0: nothing to do")
        return
    got = run.values["negative"]() if callable(run.values.get("negative")) else None
    if got is None:
        run.note("off: there is no negative prompt to take out")
        return
    unit = direction(*got)
    if unit is None:
        run.note("the negative prompt has no usable direction, so nothing was taken out")
        return
    tags = run.values["text_tags"]
    keep = bool(run.settings.get("keep_size", True))
    run.hooks.text_edits.append(lambda embeds: erase(embeds, tags, unit, strength, mode, keep))
    run.note(f"{mode} {strength:.2f} on the prompt's words")
