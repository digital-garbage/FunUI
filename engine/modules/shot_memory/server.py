"""Shot memory on the starting noise: the coarse part (one value per cell per channel) is blended toward a liked shot's."""

import math

import torch
import torch.nn.functional as F

CELL = 4        # latent pixels per coarse cell: 64 image px on H3's 16x VAE


def coarse_of(video):
    """[1, C, T, H, W] noise -> its coarse part [C, h, w], unit variance, or None."""
    if video.dim() != 5 or video.shape[0] != 1:
        return None
    _b, c, t, H, W = video.shape
    h, w = H // CELL, W // CELL
    if h < 2 or w < 2:          # a layout needs cells to compare; one cell has no spread
        return None
    blocks = video[0, :, :, :h * CELL, :w * CELL].float().reshape(c, t, h, CELL, w, CELL)
    return blocks.mean(dim=(1, 3, 5)) * math.sqrt(t * CELL * CELL)


def with_coarse(video, coarse):
    """`video` with its coarse part replaced by `coarse` [C, h, w]; the fine part kept."""
    _b, c, t, _H, _W = video.shape
    h, w = coarse.shape[-2:]
    core = video[0, :, :, :h * CELL, :w * CELL].float().reshape(c, t, h, CELL, w, CELL)
    delta = coarse.to(core) / math.sqrt(t * CELL * CELL) - core.mean(dim=(1, 3, 5))
    core = core + delta[:, None, :, None, :, None]
    out = video.clone()
    out[0, :, :, :h * CELL, :w * CELL] = core.reshape(c, t, h * CELL, w * CELL).to(video.dtype)
    return out


def fit(coarse, h, w):
    """A stored coarse map on this run's grid. Another resolution is resampled and re-standardised: the layout survives,
    exact Gaussianity does not."""
    coarse = coarse.float()
    if tuple(coarse.shape[-2:]) == (h, w):
        return coarse
    x = F.interpolate(coarse[None], size=(h, w), mode="bilinear", align_corners=False)[0]
    return (x - x.mean()) / x.std().clamp(min=1e-6)


def blend(own, parent_coarse, amount):
    """The layout to start from: the liked shot's, `amount` of the way."""
    coarse = amount * fit(parent_coarse, *own.shape[-2:]) + math.sqrt(1.0 - amount ** 2) * own
    # Unit variance only holds when the two layouts are unrelated. Rerunning the liked shot's own seed makes them the same
    # pattern and the blend stacks it (1.41x at 0.7): back to a normal-strength layout, per channel. Only ever down.
    return coarse / coarse.std(dim=(1, 2), keepdim=True).clamp(min=1.0)


def sample(run) -> None:
    got = run.learned
    if not got or "amount" not in got:
        raise ValueError("Shot memory: the request carries no draw (it is made on your computer when the run is sent; "
                         "this request came from elsewhere).")
    parent = None
    if got.get("parent"):
        import base64

        import numpy as np
        entry = got["parent"]
        parent = torch.from_numpy(np.frombuffer(base64.b64decode(entry["data"]), dtype=np.dtype(entry["dtype"])).reshape(entry["shape"]).copy())
    amount = float(got["amount"])
    prompt = run.values.get("prompt") if run.values.get("plain_prompt") is None else run.values["plain_prompt"]
    if prompt is not None:
        pooled = prompt.detach().float()
        while pooled.dim() > 1:
            pooled = pooled.mean(dim=0)
        run.capture("cond", pooled.half())

    def edit(noise):
        video = noise[0]
        own = coarse_of(video)
        if own is None:
            run.note(f"inactive: the picture is under {2 * CELL}x{2 * CELL} latent px (two layout cells a side) or batched, "
                     "so shot memory leaves it alone")
            return noise
        coarse = own
        if parent is not None:
            coarse = blend(own, parent, amount)
            video = with_coarse(video, coarse)
            if amount:
                import hashlib
                run.values["layout_key"] = int.from_bytes(hashlib.blake2b(
                    entry["data"].encode(), digest_size=7).digest(), "big")
            run.note(f"started from a liked layout at amount {amount:.2f}")
        else:
            run.note("started fresh")
        run.capture("coarse", coarse.half().cpu())
        return [video, *noise[1:]]

    previous = run.values.get("noise_edit")
    run.values["noise_edit"] = edit if previous is None else (lambda noise: edit(previous(noise)))
