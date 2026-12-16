"""The two stages' arithmetic: the small grid, the schedules, and resizing a video latent. Ported from v5."""

import torch
import torch.nn.functional as F

METHODS = ("bicubic", "mitchell", "catmull-rom", "lanczos", "bislerp", "bilinear", "area", "nearest-exact")


def small_grid(h, w, size):
    """The first stage's latent grid: about `size` of each side, kept even (H3 patches 2x2), never larger than the full
    one, and of the SAME shape as the full picture (rounding each side on its own bent the shape by up to 6 percent)."""
    best = None
    for h1 in range(2, h + 1, 2):
        for w1 in range(2, w + 1, 2):
            shape_error = abs(w1 / h1 - w / h) / (w / h)
            cost = 4 * shape_error + abs(h1 / h - size) + abs(w1 / w - size)
            if best is None or cost < best[0]:
                best = (cost, h1, w1)
    return (best[1], best[2]) if best else (h, w)


def whole_range(sigmas, steps):
    """The whole schedule, 1 to 0, in `steps` steps: the run's sigmas read at evenly spaced places."""
    total = len(sigmas) - 1
    if steps == total:
        return sigmas
    at = torch.linspace(0, total, steps + 1, dtype=torch.float64)
    lo = at.floor().long().clamp(max=total)
    hi = (lo + 1).clamp(max=total)
    frac = (at - lo).to(device=sigmas.device, dtype=sigmas.dtype)
    lo, hi = lo.to(sigmas.device), hi.to(sigmas.device)
    return sigmas[lo] * (1 - frac) + sigmas[hi] * frac


def backed_up(sigmas, steps, amount, start=0.0, clean_handoff=False):
    """The full-size stage's schedule. The hand-over starts `amount` of the way from the cut back to the sigma before it.
    `start` > 0 names that noise level directly and wins over `amount`; a level below where the first stage stopped
    cannot take noise away, so the back-up amount is used instead. A finished first stage hands over a clean latent, so its
    requested start level rescales the remaining schedule even when it is below the schedule's original cut."""
    second = sigmas[steps:].clone()
    if start and clean_handoff:
        base = float(second[0])
        if base > 0.0:
            second *= float(start) / base
        second[0] = float(start)
        return second
    if start and float(start) > float(second[0]):
        top = float(second[0]) + 0.95 * (float(sigmas[steps - 1]) - float(second[0])) if steps >= 1 else float(sigmas[0])
        second[0] = min(float(start), top)
        return second
    amount = max(0.0, min(0.95, float(amount)))        # 1.0 would start at the previous step's own sigma
    if amount > 0.0 and steps >= 1:
        second[0] = second[0] + amount * (sigmas[steps - 1].to(second) - second[0])
    return second


def joined(own, second):
    """A second stage's own schedule (already cut at the same step) started at the hand-over's sigma, or None when it
    cannot join (another number of steps, or not falling all the way)."""
    own = own.to(device=second.device, dtype=second.dtype).clone()
    if len(own) != len(second):
        return None
    # A different scheduler (e.g. simple after h3_balanced) can put the next
    # point above the hand-off. Fit its remaining shape to the available range.
    if len(own) > 1 and own[0] > 0 and own[1] >= second[0]:
        own *= second[0] / own[0]
    own[0] = second[0]
    if len(own) > 1 and bool((own[1:] >= own[:-1]).any()):
        return None
    return own


# --- resizing ------------------------------------------------------------------------------------------------

def _bc_kernel(B, C):
    """Mitchell-Netravali cubic family; Mitchell is B=C=1/3, Catmull-Rom is B=0 C=1/2. Support 2."""
    def k(x):
        x = x.abs()
        near = ((12 - 9 * B - 6 * C) * x ** 3 + (-18 + 12 * B + 6 * C) * x ** 2 + (6 - 2 * B)) / 6
        far = ((-B - 6 * C) * x ** 3 + (6 * B + 30 * C) * x ** 2 + (-12 * B - 48 * C) * x + (8 * B + 24 * C)) / 6
        return torch.where(x < 1, near, torch.where(x < 2, far, torch.zeros(())))
    return k, 2.0


def _lanczos_kernel(x, a=3):
    return torch.where(x.abs() < a, torch.sinc(x) * torch.sinc(x / a), torch.zeros(()))


KERNELS = {"mitchell": _bc_kernel(1 / 3, 1 / 3), "catmull-rom": _bc_kernel(0.0, 0.5), "lanczos": (_lanczos_kernel, 3.0)}


def _weights(n_in, n_out, like, kernel, support):
    """A separable filter as a matrix [n_out, n_in], rows summing to 1 (the footprint widens when shrinking, as PIL's)."""
    scale = n_in / n_out
    centre = (torch.arange(n_out, dtype=torch.float32) + 0.5) * scale
    taps = torch.arange(n_in, dtype=torch.float32) + 0.5
    d = (taps[None, :] - centre[:, None]) / max(scale, 1.0)
    w = kernel(d) * (d.abs() < support)
    return (w / w.sum(1, keepdim=True)).to(device=like.device, dtype=like.dtype)


def _filtered(video, h, w, name):
    """These filters done on the numbers themselves (a 24-channel latent is no 8-bit picture)."""
    kernel, support = KERNELS[name]
    wh = _weights(video.shape[-2], h, video, kernel, support)
    ww = _weights(video.shape[-1], w, video, kernel, support)
    return torch.einsum("hH,bcfHW,wW->bcfhw", wh, video, ww)


def bislerp(samples, width, height):
    """Spherical-linear resize of [N, C, H, W], ported from ComfyUI's comfy.utils.bislerp (GPL-3.0)."""
    def slerp(b1, b2, r):
        c = b1.shape[-1]
        b1_norms = torch.norm(b1, dim=-1, keepdim=True)
        b2_norms = torch.norm(b2, dim=-1, keepdim=True)
        b1_normalized = b1 / b1_norms
        b2_normalized = b2 / b2_norms
        b1_normalized[b1_norms.expand(-1, c) == 0.0] = 0.0
        b2_normalized[b2_norms.expand(-1, c) == 0.0] = 0.0
        dot = (b1_normalized * b2_normalized).sum(1)
        omega = torch.acos(dot)
        so = torch.sin(omega)
        res = (torch.sin((1.0 - r.squeeze(1)) * omega) / so).unsqueeze(1) * b1_normalized \
            + (torch.sin(r.squeeze(1) * omega) / so).unsqueeze(1) * b2_normalized
        res *= (b1_norms * (1.0 - r) + b2_norms * r).expand(-1, c)
        res[dot > 1 - 1e-5] = b1[dot > 1 - 1e-5]
        res[dot < 1e-5 - 1] = (b1 * (1.0 - r) + b2 * r)[dot < 1e-5 - 1]
        return res

    def bilinear_data(length_old, length_new, device):
        coords_1 = torch.arange(length_old, dtype=torch.float32, device=device).reshape((1, 1, 1, -1))
        coords_1 = F.interpolate(coords_1, size=(1, length_new), mode="bilinear")
        ratios = coords_1 - coords_1.floor()
        coords_1 = coords_1.to(torch.int64)
        coords_2 = torch.arange(length_old, dtype=torch.float32, device=device).reshape((1, 1, 1, -1)) + 1
        coords_2[:, :, :, -1] -= 1
        coords_2 = F.interpolate(coords_2, size=(1, length_new), mode="bilinear").to(torch.int64)
        return ratios, coords_1, coords_2

    orig_dtype = samples.dtype
    samples = samples.float()
    n, c, h, w = samples.shape
    h_new, w_new = height, width
    ratios, coords_1, coords_2 = bilinear_data(w, w_new, samples.device)
    coords_1, coords_2 = coords_1.expand((n, c, h, -1)), coords_2.expand((n, c, h, -1))
    ratios = ratios.expand((n, 1, h, -1))
    pass_1 = samples.gather(-1, coords_1).movedim(1, -1).reshape((-1, c))
    pass_2 = samples.gather(-1, coords_2).movedim(1, -1).reshape((-1, c))
    ratios = ratios.movedim(1, -1).reshape((-1, 1))
    result = slerp(pass_1, pass_2, ratios).reshape(n, h, w_new, c).movedim(-1, 1)
    ratios, coords_1, coords_2 = bilinear_data(h, h_new, samples.device)
    coords_1 = coords_1.reshape((1, 1, -1, 1)).expand((n, c, -1, w_new))
    coords_2 = coords_2.reshape((1, 1, -1, 1)).expand((n, c, -1, w_new))
    ratios = ratios.reshape((1, 1, -1, 1)).expand((n, 1, -1, w_new))
    pass_1 = result.gather(-2, coords_1).movedim(1, -1).reshape((-1, c))
    pass_2 = result.gather(-2, coords_2).movedim(1, -1).reshape((-1, c))
    ratios = ratios.movedim(1, -1).reshape((-1, 1))
    result = slerp(pass_1, pass_2, ratios).reshape(n, h_new, w_new, c).movedim(-1, 1)
    return result.to(orig_dtype)


def downscale_to(video, h, w):
    """Antialiased bicubic, frames independent."""
    b, c, f, hh, ww = video.shape
    if (hh, ww) == (h, w):
        return video
    x = video.permute(0, 2, 1, 3, 4).reshape(b * f, c, hh, ww)
    x = F.interpolate(x.float(), size=(h, w), mode="bicubic", antialias=True, align_corners=False)
    return x.reshape(b, f, c, h, w).permute(0, 2, 1, 3, 4).to(dtype=video.dtype)


def resize_video(video, h, w, method="bicubic"):
    """Every frame of [B, C, F, H, W] to h x w by `method`, frames independent (time is never resampled)."""
    if tuple(video.shape[-2:]) == (h, w):
        return video
    if method == "bicubic":
        return downscale_to(video, h, w)
    if method in KERNELS:
        return _filtered(video.float(), h, w, method).to(video.dtype)
    b, c, f, hh, ww = video.shape
    x = video.permute(0, 2, 1, 3, 4).reshape(b * f, c, hh, ww).float()
    if method == "bislerp":
        x = bislerp(x, w, h)
    else:
        x = F.interpolate(x, size=(h, w), mode=method, **({"align_corners": False} if method == "bilinear" else {}))
    return x.reshape(b, f, c, h, w).permute(0, 2, 1, 3, 4).to(video.dtype)
