"""Post look and watermark on the decoded frames: one fixed curve for the clip, then edge smoothing, then the mark."""

import math

import numpy as np
import torch
import torch.nn.functional as F

from shared import fonts

from . import watermark

SMOOTHINGS = ("off", "light", "strong")
_AMOUNT = {"light": 0.5, "strong": 1.0}
_CHUNK = 8                                                    # frames per step: the float working copy stays small on a long 4K clip
_SAMPLE_FRAMES, _SAMPLE_PIXELS = 16, 1_000_000
_TARGET_MEDIAN, _MAX_STRETCH = 0.45, 0.15                     # brightness aims the median luma here; contrast moves each end by at most this


def _luma(f):
    """f: [T, 3, H, W] -> [T, 1, H, W]."""
    return f[:, 0:1] * 0.299 + f[:, 1:2] * 0.587 + f[:, 2:3] * 0.114


def clip_look(images, values):
    """-> {"lo", "hi", "gamma"} as plain floats, measured on a sample of the clip."""
    look = {"lo": 0.0, "hi": 1.0, "gamma": 1.0}
    if not (values.get("auto_contrast") or values.get("auto_brightness")) or len(images) == 0:
        return look
    n = len(images)
    pick = sorted({round(i * (n - 1) / max(_SAMPLE_FRAMES - 1, 1)) for i in range(min(_SAMPLE_FRAMES, n))})
    luma = _luma(images[pick].permute(0, 3, 1, 2).float()).flatten()
    luma = luma[::max(1, luma.numel() // _SAMPLE_PIXELS)]
    if values.get("auto_contrast"):
        lo, hi = (float(v) for v in torch.quantile(luma, luma.new_tensor([0.01, 0.99])))
        look["lo"], look["hi"] = min(lo, _MAX_STRETCH), max(hi, 1.0 - _MAX_STRETCH)
        luma = ((luma - look["lo"]) / (look["hi"] - look["lo"])).clamp(0, 1)
    if values.get("auto_brightness"):
        mid = min(max(float(luma.median()), 0.02), 0.98)
        look["gamma"] = min(max(math.log(_TARGET_MEDIAN) / math.log(mid), 0.75), 1.33)
    return look


def smooth(x, level):
    """x: [T, H, W, 3] floats in 0..1 with edges anti-aliased (only pixels on a contrasty edge are blended with their 3x3 neighbours)."""
    amount = _AMOUNT.get(level)
    if amount is None:
        return x
    f = x.permute(0, 3, 1, 2).float()
    p = F.pad(_luma(f), (1, 1, 1, 1), mode="replicate")
    contrast = F.max_pool2d(p, 3, 1) + F.max_pool2d(-p, 3, 1)          # local max - local min
    edge = ((contrast - 0.04) / 0.16).clamp(0, 1) * amount
    blur = F.avg_pool2d(F.pad(f, (1, 1, 1, 1), mode="replicate"), 3, 1)
    return (f + (blur - f) * edge).permute(0, 2, 3, 1).to(x.dtype)


def finish(x, values, look):
    """One chunk x [T, H, W, 3] through the whole look; the same shape, dtype and device back."""
    sat = float(values.get("saturation", 1.0))
    if look["lo"] == 0.0 and look["hi"] == 1.0 and look["gamma"] == 1.0 and sat == 1.0:
        return smooth(x, values.get("smoothing", "off"))
    f = x.permute(0, 3, 1, 2).float()
    if look["lo"] != 0.0 or look["hi"] != 1.0:
        f = ((f - look["lo"]) / (look["hi"] - look["lo"])).clamp(0, 1)
    if look["gamma"] != 1.0:
        f = f.clamp(0, 1) ** look["gamma"]
    if sat != 1.0:
        grey = _luma(f)
        f = (grey + (f - grey) * sat).clamp(0, 1)
    return smooth(f.permute(0, 2, 3, 1).to(x.dtype), values.get("smoothing", "off"))


def neutral(values) -> bool:
    return (values.get("smoothing", "off") == "off" and not values.get("auto_contrast") and not values.get("auto_brightness")
            and float(values.get("saturation", 1.0)) == 1.0 and values.get("watermark", "off") == "off")


def idle(values) -> bool:
    """Nothing to do with these settings: the look is untouched and the file is the default one (automatic encoder, H.264, high), so a
    clip already written that way (a streamed run's parts) can stay as it is."""
    return (neutral(values) and values.get("encoder", "auto") == "auto" and values.get("codec", "h264") == "h264"
            and values.get("quality", "high") == "high")


def apply(images, values, picture=None, look=None):
    """`images` [T, H, W, 3] floats 0..1 -> the same clip with the look and the watermark; the clip itself when nothing is set. `look`:
    one measured before (a streamed clip keeps the first chunk's, so its chunks match)."""
    if neutral(values):
        return images
    look = look or clip_look(images, values)
    mark = watermark.build(values, images.shape[2], images.shape[1], picture)       # last: nothing before it can touch the mark
    out = torch.empty_like(images)
    for i in range(0, len(images), _CHUNK):
        f = finish(images[i:i + _CHUNK], values, look)
        if mark is not None:
            f = f.clone()
            part = watermark.corner(f, mark)
            part.copy_(watermark.blend(part, mark))
        out[i:i + _CHUNK] = f
    return out


def post(run) -> None:
    values = dict(run.settings)
    if run.values.get("clarity_applied"):
        values["smoothing"] = "off"
    picture = None
    packed = (run.learned or {}).get("picture")
    if packed:
        from client import learning
        picture = learning.decode_array(packed)
    if (values.get("watermark") == "picture" and picture is None) or (values.get("watermark") == "text" and not str(values.get("watermark_text") or "").strip()):
        values["watermark"] = "off"                        # a mark with nothing to draw never costs the finished video
        if not run.values.get("chunk"):
            run.note("no watermark: there is nothing to draw")
    if values.get("watermark") == "text" and not run.values.get("chunk"):
        _, unread = fonts.plain(str(values["watermark_text"]).strip(), 64)
        if unread:
            run.note(f"no font on the backend's computer has these characters of the watermark, so they are empty boxes in the video: {' '.join(unread)}")
    run.values["encode"] = {k: values[k] for k in ("encoder", "codec", "quality") if values.get(k)}
    if neutral(values):
        return
    state = run.values.get("stream")                  # a streamed run: one chunk at a time, the look measured on the first
    keep = run.values.pop("keep_clean", None)
    if keep is not None:
        keep(run.values["pictures"])
    look = None
    if state is not None:
        look = state.get("look")
        if look is None and len(run.values["pictures"]):         # Cut opening may take a whole chunk: the look is measured on the first one with frames
            look = state["look"] = clip_look(run.values["pictures"], values)
    run.values["pictures"] = apply(run.values["pictures"], values, picture, look)
    if state is not None and run.values.get("chunk", 0) > 0:
        return
    bits = [f"{k} {values[k]}" for k in ("smoothing", "saturation", "watermark") if values.get(k) not in ("off", 1.0, None)]
    bits += [k.replace("_", " ") for k in ("auto_contrast", "auto_brightness") if values.get(k)]
    run.note(", ".join(bits))
