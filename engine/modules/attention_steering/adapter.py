"""A rank-eight residual at the output of H3's token refiner.

Replay signed perturbations on the client. The fixed input/output projections are
regenerated on the worker. Only a small mixing matrix changes between jobs.
"""
import hashlib

import numpy as np

KIND = "h3_reader"
ROW = "reader_trial_v1"
SCOPE = "reader_scope_v1"
RANK = 8


def freedom(text, missed=0):
    """Use distinct words and explicit clauses as a proxy for how much was specified."""
    import re
    words = set(re.findall(r"[^\W_]+", (text or "").casefold()))
    clauses = len(re.findall(r"[,;.!?\n]+(?=\s*\w)", text or ""))
    detail = len(words) + min(2 * clauses, len(words))
    return max(.08, .65 ** min(3, missed) / (1 + max(0, detail - 12) / 12))


def scope(files, reading):
    parts = [(files.get(k) or {}).get("sha256", "") for k in ("text_encoder", "denoiser")]
    return hashlib.blake2b("|".join([reading, *parts]).encode(), digest_size=16).hexdigest()


def fit(rows, identity):
    """Replay makes changing or forgetting any rating reversible, including delayed ratings."""
    target = np.frombuffer(bytes.fromhex(identity), dtype=np.uint8)
    weights = np.zeros((RANK, RANK))
    count = 0
    for row in rows:
        data = row["rows"]
        trial = data.get(ROW)
        if not (np.array_equal(data.get(SCOPE), target) and isinstance(trial, np.ndarray)
                and trial.shape == weights.shape and trial.dtype.kind == "f"
                and np.isfinite(trial).all() and np.abs(trial).max() <= 1.):
            continue
        if not row["reward"] or set(row.get("faults") or {}) in ({"variability"}, {"adherence"}):
            continue
        reward = {"great": .65, "exceptional": 1.}.get(row.get("grade"), .25) if row["reward"] > 0 else -1.
        # A small, bounded evolution strategy update. Do not reinforce the entire
        # inherited matrix each time an unrelated exploration gets a good score.
        weights = .985 * weights + .32 * reward * trial
        weights /= max(1., np.linalg.norm(weights) / 2.)
        count += 1
    return weights, count


def prepare(run, exploration):
    identity = scope(run.model_files, run.reading)
    weights, count = fit(run.taste.rows(KIND), identity)
    rng = np.random.default_rng([int(run.seed or 0) % (1 << 64), 8129])
    trial = rng.choice([-1., 1.], size=weights.shape) * (exploration / np.sqrt(RANK))
    return dict(scope=identity, count=count, weights=weights.tolist(), trial=trial.tolist())


class Reader:
    def __init__(self, run, plan):
        import torch
        self.run = run
        manifest = run.values["sampling_manifest"]
        identity = scope(manifest["model"]["files"], getattr(run.model, "reading", "once"))
        if plan.get("scope") != identity:
            raise ValueError("Reader adapter belongs to a different H3 model or reading")
        self.identity = torch.tensor(list(bytes.fromhex(identity)), dtype=torch.uint8, device="cpu")
        self.count = int(plan["count"])
        weights, self.trial = [torch.tensor(plan[k], device="cpu", dtype=torch.float32) for k in ("weights", "trial")]
        if (any(t.shape != (RANK, RANK) or not torch.isfinite(t).all() for t in (weights, self.trial))
                or weights.norm() > 2.001 or self.trial.abs().max() > .354):
            raise ValueError("Invalid reader adapter weights")
        self.matrix = weights + self.trial
        self.active = bool(self.matrix.any())
        self.learning = bool(self.trial.any())
        self.projections = None
        self.pending = None
        self.applied = False
        self.scale = 1.

    def apply(self, words, measure):
        import torch
        from torch.nn.functional import normalize
        if not self.active:
            return words
        if self.projections is None:
            width = words.shape[-1]
            rng = np.random.default_rng(71439)
            left, right = torch.from_numpy(rng.standard_normal((2, RANK, width), dtype=np.float32))
            self.projections = left.T.to(words.device), (self.matrix @ normalize(right, dim=1)).to(words.device)
        left, right = self.projections
        x = words.float()
        unit = normalize(x, dim=-1)
        response = (unit @ left).tanh() @ right
        # Keep the row length and bound the tangent even on unusual text activations.
        delta = response - (response * unit).sum(-1, keepdim=True) * unit
        self.scale = self.run.values.get("adapter_scale", 1.)
        delta = .10 * self.scale * delta / delta.norm(dim=-1, keepdim=True).clamp_min(1.)
        edited = (normalize(unit + delta, dim=-1) * x.norm(dim=-1, keepdim=True)).to(words)
        edited = torch.where(torch.isfinite(edited).all(-1, keepdim=True), edited, words)
        protected = self.run.values.get("adapter_protected")
        if protected and self.run.values.get("own_prompt", True):
            edited[protected] = words[protected]
        if measure:
            self.pending = (edited != words).any(-1).sum()
        return edited

    def report(self):
        rows = int(self.pending) if self.pending is not None else 0
        self.pending = None
        self.applied |= rows > 0
        label = "trial" if self.count == 1 else "trials"
        return f", reader adapter {rows} rows changed, {self.count} rated {label}, reader strength {self.scale:.0%}" + ("" if self.learning else " (fixed)")

    def save(self):
        if self.applied and self.learning:
            self.run.capture(ROW, self.trial)
            self.run.capture(SCOPE, self.identity)
