"""Second pass at the sample station: the module tells the model how to resample the finished clip and how to sample it again."""

from pathlib import Path

import torch
import torch.nn.functional as F

from engine.modules.two_stage.server import _load_upscaler


def downscale_to(video, h, w):
    """Antialiased bicubic, frames independent (a 2x2 box came back soft and aliased)."""
    b, c, f, hh, ww = video.shape
    if (hh, ww) == (h, w):
        return video
    x = video.permute(0, 2, 1, 3, 4).reshape(b * f, c, hh, ww)
    x = F.interpolate(x.float(), size=(h, w), mode="bicubic", antialias=True, align_corners=False)
    return x.reshape(b, f, c, h, w).permute(0, 2, 1, 3, 4).to(dtype=video.dtype)


def sample(run) -> None:
    s = run.settings
    sha = s.get("upscaler") or ""
    if not sha:
        raise ValueError("Second pass: no latent upscaler file is picked.")
    scale, operation = float(s.get("scale", 2.0)), s.get("operation", "sharpen")
    if operation not in ("sharpen", "upscale"):
        raise ValueError(f"Second pass has no operation {operation!r}.")
    denoise = float(s.get("denoise", 0.4))
    if not 0.0 < denoise <= 1.0:
        raise ValueError("Second pass denoise must be above 0 and at most 1.")
    path = Path(run.ctx.model_file(sha))
    net, parts = run.ctx.extra(("two_stage", "upscaler", sha), lambda: _load_upscaler(path), lambda n: {"two_stage.upscaler": n})
    name = parts["two_stage.upscaler"]

    def resample(video, audio):
        h, w = int(video.shape[-2]), int(video.shape[-1])
        dtype = next(net.parameters()).dtype
        with run.ctx.memory.use(name), torch.inference_mode():
            device = next(net.parameters()).device
            up = net.funui_latent_upscale(video.to(device=device, dtype=dtype), scale=scale).to(device=video.device, dtype=video.dtype)
        if operation == "sharpen":
            video = downscale_to(up, h, w)
            run.note(f"sharpen: {scale:g}x up and back to {h}x{w}")
        else:
            video = up
            run.note(f"upscale: {h}x{w} -> {up.shape[-2]}x{up.shape[-1]} latent ({up.shape[-2] * up.shape[-1] / (h * w):.2g}x the work in the second pass)")
        return video, audio

    run.values["second_pass"] = {"resample": resample, "steps": int(s.get("steps", 6)), "denoise": denoise,
                                 "sampler": s.get("sampler", "euler"), "schedule": s.get("schedule", "simple")}
    run.note(f"{Path(path).name}: {operation}, {scale:g}x, denoise {denoise:g}, {int(s.get('steps', 6))} step(s)")
