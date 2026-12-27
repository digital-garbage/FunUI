"""EchoShift on the model's answer: the late half of the steps is steered away from the disliked clips of the bank."""

import base64

import numpy as np
import torch
import torch.nn.functional as F

from shared.gates import late_half

MIN_FOR_PULL = 2
_DESC = 512


def decode(entry):
    a = np.frombuffer(base64.b64decode(entry["data"]), dtype=np.dtype(entry["dtype"])).reshape(entry["shape"]).copy()
    return torch.from_numpy(a)


def _pooled(cond):
    if not torch.is_tensor(cond):
        return None
    p = cond.detach().float()
    while p.dim() > 1:
        p = p.mean(0)
    return p


def _frames(latent):
    """[C, T, H, W] -> [T, C*H*W] float."""
    return latent.permute(1, 0, 2, 3).reshape(latent.shape[1], -1).float()


def _fingerprint(frames):
    return F.normalize(F.adaptive_avg_pool1d(frames.unsqueeze(1), _DESC).squeeze(1), dim=-1)


class Bank:
    """The rated clips of the run, prepared once per (device, C, H, W)."""

    def __init__(self, negatives, positives):
        self.negatives, self.positives = negatives, positives
        self._ready = {}

    @classmethod
    def from_learned(cls, got):
        def side(items):
            out = []
            for e in items or []:
                lat = decode(e["latent"])
                if lat.dim() == 4:
                    out.append({"latent": lat, "cond": decode(e["cond"]) if "cond" in e else None})
            return out
        got = got or {}
        return cls(side(got.get("neg")), side(got.get("pos")))

    def at(self, device, c, h, w):
        key = (str(device), c, h, w)
        if key not in self._ready:
            self._ready[key] = self._prepare(device, c, h, w)
        return self._ready[key]

    def _prepare(self, device, c, h, w):
        def fits(entry):
            lat = entry["latent"]
            return lat.shape[0] == c and lat.shape[2] == h and lat.shape[3] == w

        negs = [e for e in self.negatives if fits(e)]
        poss = [e for e in self.positives if fits(e)]
        if not negs:
            return None
        units, descs, owner, conds = [], [], [], []
        for i, e in enumerate(negs):
            f = _frames(e["latent"].to(device))
            descs.append(_fingerprint(f))
            units.append(F.normalize(f, dim=-1).half())
            owner += [i] * f.shape[0]
            conds.append(e.get("cond"))
        units = torch.cat(units)
        pull = None
        if len(negs) >= MIN_FOR_PULL and len(poss) >= MIN_FOR_PULL:
            liked = torch.cat([F.normalize(_frames(e["latent"].to(device)), dim=-1) for e in poss])
            diff = liked.mean(0) - units.float().mean(0)
            n = diff.norm()
            if torch.isfinite(n) and n > 1e-8:
                pull = diff / n
        return torch.cat(descs), units, torch.tensor(owner, device=device), conds, pull


def shift(video, bank, strength, threshold, cond=None):
    """One step's x0 video [B, C, T, H, W] -> the shifted one, or None when nothing changed."""
    b, c, t, h, w = video.shape
    ready = bank.at(video.device, c, h, w)
    if ready is None:
        return None
    desc, units, owner, conds, pull = ready
    current = _pooled(cond)
    weights = torch.ones(len(conds), device=video.device)
    if current is not None:
        for i, stored in enumerate(conds):
            if torch.is_tensor(stored) and stored.numel() == current.numel():
                weights[i] = F.cosine_similarity(current.to(video.device), stored.to(video.device).float(), dim=0).clamp(0.0, 1.0)
    out = []
    for sample in video:
        f = _frames(sample)
        best, idx = ((_fingerprint(f) @ desc.T) * weights[owner]).max(dim=1)
        g = ((best - threshold) / max(1e-6, 1.0 - threshold)).clamp(0.0, 1.0) * strength
        matched = units[idx].float()
        coef = (f * matched).sum(-1).clamp(min=0.0)          # only frames that point AT it
        f = f - (g * coef).unsqueeze(1) * matched
        if pull is not None:
            f = f + strength * f.norm(dim=-1, keepdim=True) * pull.unsqueeze(0)
        out.append(f.reshape(t, c, h, w).permute(1, 0, 2, 3))
    return torch.stack(out).to(video.dtype)


def sample(run) -> None:
    strength, threshold = float(run.settings.get("strength", 0.3)), float(run.settings.get("threshold", 0.6))
    got = run.learned
    if not got or "bank" not in got:
        raise ValueError("EchoShift: the request carries no clips (they are picked on your computer when the run is sent; "
                         "this request came from elsewhere).")
    bank = Bank.from_learned(got["bank"])
    state = run.hooks.state
    cond = run.values.get("prompt") if run.values.get("plain_prompt") is None else run.values["plain_prompt"]
    pooled = _pooled(cond)
    if pooled is not None:
        run.capture("cond", pooled.half())
    live = {"acted": 0}

    def model_call(call, x, sigma, *rest):
        out = call(x, sigma, *rest)
        if state.probing:
            return out
        video, rebuild = state.video_of(out)
        if state.step >= state.steps - 1:
            run.capture("latent", video[0].detach().half(), finished=True)
        amount = strength * late_half(state.step, state.steps)
        if amount <= 0.0 or video.dim() != 5:
            return out
        shifted = shift(video, bank, amount, threshold, cond)
        if shifted is None:
            return out
        live["acted"] += 1
        return rebuild(shifted)

    run.hooks.add("model_call", model_call)

    def report(i, x, denoised):
        if i + 1 < state.steps:
            return
        if strength <= 0.0:
            run.note("strength 0: learning only")
        elif not bank.negatives:
            run.note("learning: nothing disliked banked yet")
        elif not live["acted"]:
            run.note("changed nothing: no disliked clip of this size, or the run is too short for the late steps to open")
        else:
            run.note(f"steered {live['acted']} step(s) from {len(bank.negatives)} disliked, {len(bank.positives)} liked clip(s)")

    run.hooks.add("step_after", report)
