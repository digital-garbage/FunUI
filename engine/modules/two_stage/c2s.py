"""Coarse-to-Sparse diffusion (C2S, Xiao, Wu and Wetzstein, arXiv 2612.10446) with the spectral hand-over of SPEED (Xiao, Chao, Yariv
and Wetzstein, arXiv 2605.18736), ported for H3. Both are training-free; nothing here comes from their code (none was published).

A diffusion model settles coarse structure first and fine detail last, in the order of the data's power spectrum P(w) = A |w|^-beta.
From that spectrum and two knobs this module gives, for every step:

- the coarse schedule: the smallest spatial and temporal scale whose Nyquist limit lies above the highest frequency that has come
  out of the noise by then (error tolerance `delta`, eq. 5 to 7 of C2S). Early steps run on a smaller grid and on fewer latent frames;
- the spectral hand-over between two grids (SPEED, section 4.1): the noisy state's cosine spectrum goes into the low corner of the
  bigger spectrum, the new high frequencies get fresh noise at the current noise level, and the state is rescaled and its time
  re-indexed so that it is again a proper flow-matching state;
- the sparse schedule: the size of the attention window around each picture token, one period of the highest frequency that is
  resolved to uncertainty `eta` (eq. 10 to 12 of C2S), in tokens at the current grid, separately in space and time, never smaller
  than the grid at the lowest scale (their B.2). Text, sound and conditions keep attending to everything.

The power law is measured on the latents H3 itself makes: every finished H3 video adds its spectrum to a running fit kept in the
backend's data folder (`fit_from`, `remember`, `fitted`). Until the first one, the values C2S fitted for WAN 2.2 video latents stand in.

Time `t` here is the flow-matching noise level (sigma): x_t = (1 - t) x0 + t noise.
"""

import json
import math
import os
import threading
from typing import Optional, Tuple

import torch

WAN_VIDEO = {"A_sp": 1392.95, "beta_sp": 2.50, "A_tm": 9.96, "beta_tm": 1.13}      # C2S table S1: what stands in before H3's own fit
REF_SIDE, REF_FRAMES = 40, 91          # the grid a stored fit is expressed for (640 px at 16x, 362 frames): A moves with the grid size
_LOCK = threading.Lock()


# --- the spectrum --------------------------------------------------------------------------------------------------

def _radial(h: int, w: int) -> torch.Tensor:
    """Spatial frequency of every FFT bin, in cycles over the shorter side (so the Nyquist limit is min(h, w) / 2)."""
    m = min(h, w)
    fh = torch.fft.fftfreq(h, d=1.0 / h).abs() * (m / h)
    fw = torch.fft.fftfreq(w, d=1.0 / w).abs() * (m / w)
    return torch.sqrt(fh[:, None] ** 2 + fw[None, :] ** 2)


def spectra(video: torch.Tensor):
    """Spatial and temporal power spectra of a video latent [C, T, H, W] (or [1, C, T, H, W]), centred, orthonormal FFT, averaged over
    channels, frames and positions as C2S B.1 does. -> ((spatial freqs, power), (temporal freqs, power)), frequencies 1 to Nyquist."""
    x = video.detach().float()
    if x.dim() == 5:
        x = x[0]
    c, t, h, w = x.shape
    x = x - x.mean(dim=(1, 2, 3), keepdim=True)
    sp = torch.fft.fft2(x, norm="ortho").abs().pow(2).mean(dim=(0, 1))           # [H, W]
    radius = _radial(h, w)
    nyq = min(h, w) // 2
    bins = radius.round().long()
    freqs, power = [], []
    for k in range(1, nyq + 1):
        sel = bins == k
        if bool(sel.any()):
            freqs.append(float(k))
            power.append(float(sp[sel].mean()))
    spatial = (torch.tensor(freqs), torch.tensor(power))
    temporal = (torch.zeros(0), torch.zeros(0))
    if t >= 4:
        tm = torch.fft.fft(x, dim=1, norm="ortho").abs().pow(2).mean(dim=(0, 2, 3))   # [T]
        ks = torch.arange(1, t // 2 + 1)
        temporal = (ks.float(), tm[ks])
    return spatial, temporal


def fit_power_law(freqs: torch.Tensor, power: torch.Tensor) -> Optional[Tuple[float, float]]:
    """Least squares of log P = log A - beta log w. -> (A, beta), or None with too few usable points."""
    ok = (freqs > 0) & (power > 0)
    if int(ok.sum()) < 3:
        return None
    lx, ly = freqs[ok].double().log(), power[ok].double().log()
    a = torch.stack([torch.ones_like(lx), -lx], dim=1)
    sol = torch.linalg.lstsq(a, ly[:, None]).solution[:, 0]
    beta = float(sol[1])
    if not math.isfinite(beta) or beta <= 0:
        return None
    return math.exp(float(sol[0])), beta


def fit_from(video: torch.Tensor) -> Optional[dict]:
    """The power law of one finished latent, expressed for the reference grid: {A_sp, beta_sp, A_tm, beta_tm} (temporal ones may be None).
    For the same picture at another size the spectrum in cycles per picture scales with the number of samples (N^2 in space, N in time),
    so A is carried to the reference grid that way."""
    x = video[0] if video.dim() == 5 else video
    _c, t, h, w = x.shape
    (fs, ps), (ft, pt) = spectra(x)
    sp = fit_power_law(fs, ps)
    if sp is None:
        return None
    out = {"A_sp": sp[0] * (REF_SIDE / min(h, w)) ** 2, "beta_sp": sp[1], "A_tm": None, "beta_tm": None}
    tm = fit_power_law(ft, pt) if len(ft) else None
    if tm is not None:
        out["A_tm"], out["beta_tm"] = tm[0] * (REF_FRAMES / t), tm[1]
    return out


def _store():
    from backend import datadir
    return datadir.path() / "c2s_spectrum_v2.json"     # v1 also learned from Gradual detail's own output, which fed its errors back


def fitted() -> dict:
    """The running fit of H3's own latents ({A_sp, beta_sp, A_tm, beta_tm, runs}), or C2S's WAN 2.2 values with runs 0."""
    try:
        with _LOCK:
            got = json.loads(_store().read_text())
        if got.get("runs", 0) > 0 and got.get("A_sp") and got.get("beta_sp"):
            return {**WAN_VIDEO, **{k: v for k, v in got.items() if v is not None}}
    except (OSError, ValueError):
        pass
    return {**WAN_VIDEO, "runs": 0}


def remember(video: torch.Tensor) -> Optional[dict]:
    """Adds one finished H3 latent to the running fit (a mean in log space over all runs so far). Only the four numbers are kept."""
    one = fit_from(video)
    if one is None:
        return None
    with _LOCK:
        try:
            old = json.loads(_store().read_text())
        except (OSError, ValueError):
            old = {}
        new = {"runs": int(old.get("runs", 0)) + 1}
        for part in ("sp", "tm"):
            n = int(old.get(f"runs_{part}", 0))
            a_old, b_old = old.get(f"A_{part}"), old.get(f"beta_{part}")
            a_new, b_new = one.get(f"A_{part}"), one.get(f"beta_{part}")
            if a_new is None:
                new.update({f"A_{part}": a_old, f"beta_{part}": b_old, f"runs_{part}": n})
            elif n == 0 or a_old is None:
                new.update({f"A_{part}": a_new, f"beta_{part}": b_new, f"runs_{part}": 1})
            else:
                new.update({f"A_{part}": math.exp((math.log(a_old) * n + math.log(a_new)) / (n + 1)),
                            f"beta_{part}": (b_old * n + b_new) / (n + 1), f"runs_{part}": n + 1})
        path = _store()
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(new))
        os.replace(tmp, path)                          # whole or not at all: a cut file would start the learning over
    return new


def for_grid(spec: dict, h: int, w: int, t: int) -> dict:
    """The fit carried from the reference grid to a target latent grid (A scales with the number of samples, see `fit_from`)."""
    return {"A_sp": spec["A_sp"] * (min(h, w) / REF_SIDE) ** 2, "beta_sp": spec["beta_sp"],
            "A_tm": spec["A_tm"] * (t / REF_FRAMES), "beta_tm": spec["beta_tm"]}


# --- the schedules -------------------------------------------------------------------------------------------------

def activation_time(power: float, delta: float) -> float:
    """C2S eq. 5: the time below which a frequency of this power is no longer within delta of noise."""
    return 1.0 / (1.0 + math.sqrt(delta / (power * (1.0 + power - delta))))


def highest_active(t: float, A: float, beta: float, delta: float, limit: float) -> float:
    """C2S eq. 6: the highest frequency (up to `limit`) whose activation time is at or after t. 0 when none is."""
    if t >= activation_time(A * 1e-6 ** -beta, delta):
        return 0.0
    if activation_time(A * limit ** -beta, delta) >= t:
        return limit
    lo, hi = 1e-6, limit                           # activation time falls as the frequency rises (power falls)
    for _ in range(60):
        mid = (lo + hi) / 2
        if activation_time(A * mid ** -beta, delta) >= t:
            lo = mid
        else:
            hi = mid
    return lo


def coarse_scale(t: float, A: float, beta: float, delta: float, n: int, lowest: float) -> float:
    """C2S eq. 7 over the continuous range [lowest, 1]: the smallest scale whose Nyquist limit (s n / 2) lies above the highest active
    frequency at time t."""
    nyq = n / 2.0
    w = highest_active(t, A, beta, delta, nyq)
    return min(1.0, max(lowest, w / nyq))


def resolved(t: float, A: float, beta: float, eta: float) -> float:
    """C2S eq. 10: the highest frequency resolved to uncertainty eta at time t (sigma_t = t / (1 - t))."""
    if t <= 0:
        return math.inf
    if t >= 1:
        return 0.0
    sigma = t / (1.0 - t)
    return (A * eta / (sigma * sigma * (1.0 - eta))) ** (1.0 / beta)


def window(t: float, A: float, beta: float, eta: float, tokens: int, smallest: int, axis: Optional[int] = None) -> int:
    """C2S eq. 12: the attention window along one axis, one period of the highest eta-resolved frequency in tokens of the current grid
    (`tokens`: the grid's extent in the frequency's own unit, the shorter side for space), at least `smallest`, at most the whole axis
    (`axis` tokens, `tokens` when not given). A wavelength is the same length on both picture axes, so a wide picture's longer axis
    gets the same number of tokens, not a share of its own length."""
    axis = tokens if axis is None else axis
    w = resolved(t, A, beta, eta)
    size = axis if w <= 0 else math.ceil(tokens / w)
    return int(max(min(smallest, axis), min(axis, size)))


def even_up(x: float, cap: int) -> int:
    """The latent side for a scale: rounded up to even (H3 patches 2x2), so the Nyquist limit stays above the cutoff."""
    return int(min(cap, max(2, 2 * math.ceil(x / 2.0 - 1e-9))))


def plan(sigmas, h: int, w: int, t: int, spec: dict, delta: float, lowest_sp: float, lowest_tm: float, frames: bool):
    """The grid of every step: [(latent t, h, w)] per step, from the schedule's noise levels. `frames` False keeps every latent frame."""
    g = for_grid(spec, h, w, t)
    grids = []
    for s in [float(x) for x in sigmas[:-1]]:
        sp = coarse_scale(s, g["A_sp"], g["beta_sp"], delta, min(h, w), lowest_sp)
        hh, ww = even_up(sp * h, h), even_up(sp * w, w)
        if frames and t >= 4 and g.get("A_tm"):
            tm = coarse_scale(s, g["A_tm"], g["beta_tm"], delta, t, lowest_tm)
            tt = int(min(t, max(2, math.ceil(tm * t - 1e-9))))
        else:
            tt = t
        if grids and any(a < b for a, b in zip((tt, hh, ww), grids[-1])):
            tt, hh, ww = (max(a, b) for a, b in zip((tt, hh, ww), grids[-1]))     # the grid never shrinks again
        grids.append((tt, hh, ww))
    if grids:
        grids[-1] = (t, h, w)                         # the last step is at the full size (eq. 7 always holds 1)
    return grids


# --- the spectral hand-over (SPEED) ----------------------------------------------------------------------------------

def _dct_matrix(n: int, device, dtype=torch.float64) -> torch.Tensor:
    """The orthonormal DCT-II as a matrix [n, n] (rows: frequencies)."""
    k = torch.arange(n, dtype=dtype, device=device)[:, None]
    i = torch.arange(n, dtype=dtype, device=device)[None, :]
    m = torch.cos(math.pi * (i + 0.5) * k / n) * math.sqrt(2.0 / n)
    m[0] /= math.sqrt(2.0)
    return m


def _along(x: torch.Tensor, m: torch.Tensor, dim: int) -> torch.Tensor:
    """x with the matrix m [out, in] applied along one dim (one axis at a time: never a table of all three at once)."""
    return torch.movedim(torch.tensordot(x, m, dims=([dim], [1])), -1, dim)


def dct3(x: torch.Tensor) -> torch.Tensor:
    """Orthonormal DCT over the last three dims (time, height, width)."""
    x = x.double()
    for dim in (-3, -2, -1):
        x = _along(x, _dct_matrix(x.shape[dim], x.device), x.dim() + dim)
    return x


def idct3(c: torch.Tensor) -> torch.Tensor:
    c = c.double()
    for dim in (-3, -2, -1):
        c = _along(c, _dct_matrix(c.shape[dim], c.device).T, c.dim() + dim)
    return c


def aligned_time(t: float, r: float) -> float:
    """SPEED eq. 6: the noise level of the expanded state, r the ratio of the clean signal's coefficients between the grids."""
    return r * t / (1.0 + (r - 1.0) * t)


def expand(video: torch.Tensor, grid, t: float, generator: Optional[torch.Generator] = None):
    """SPEED's spectral noise expansion and timestep alignment of a noisy video state [B, C, T, H, W] at noise level t to the bigger
    `grid` (T2, H2, W2). -> (the state on that grid, its noise level t~). The low frequencies keep their partly denoised values, the new
    ones get t times fresh noise, then the whole is scaled by r / (1 + (r - 1) t) with r = sqrt(N2 / N1) (the orthonormal coefficients
    of the same clean signal on a grid with N2 samples instead of N1 are r times larger)."""
    t1, h1, w1 = video.shape[-3:]
    t2, h2, w2 = grid
    if (t1, h1, w1) == (t2, h2, w2):
        return video, t
    if t2 < t1 or h2 < h1 or w2 < w1:
        raise ValueError("the spectral hand-over only enlarges")
    coef = dct3(video)
    lead = video.shape[:-3]
    noise = torch.randn((*lead, t2, h2, w2), generator=generator, dtype=torch.float32).to(device=video.device, dtype=torch.float64)
    big = noise * t
    big[..., :t1, :h1, :w1] = coef
    out = idct3(big)
    r = math.sqrt((t2 * h2 * w2) / (t1 * h1 * w1))
    kappa = r / (1.0 + (r - 1.0) * t)
    return (out * kappa).to(video.dtype), aligned_time(t, r)


def renoise(x: torch.Tensor, t: float, t_new: float, generator: Optional[torch.Generator] = None) -> torch.Tensor:
    """A state at noise level t taken to the higher level t_new by the forward process (fresh noise added, the signal scaled down):
    for the parts of the sequence that do not change grid (the sound), which must share the picture's new time."""
    if t_new <= t:
        return x
    a = (1.0 - t_new) / max(1e-8, 1.0 - t)
    b = math.sqrt(max(0.0, t_new * t_new - (a * t) ** 2))
    noise = torch.randn(x.shape, generator=generator, dtype=torch.float32).to(device=x.device, dtype=x.dtype)
    return x * a + noise * b
