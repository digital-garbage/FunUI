"""A rank-eight residual on the prompt's rows: at the output of H3's token refiner, and on the picture's half of what LTX's text encoder gives.

Replay signed perturbations on the client. The fixed input/output projections are
regenerated on the worker. Only a small mixing matrix changes between jobs.
"""
import hashlib

import numpy as np

KIND = "h3_reader"
ROW = "reader_trial_v1"
SCOPE = "reader_scope_v1"
RANK = 8
LIKES = {"great": .65, "exceptional": 1.}
START, LEAST = .3, .05           # share of the maximum strength before any rating, and the least it falls to: a rated clip must still differ for the next one to teach


def freedom(text, missed=0, gentle=False):
    """How much of its strength an adapter may use. Distinct words and explicit clauses are a proxy for how much was specified:
    a detailed prompt leaves at least half, requests missed in the last clips take more away. `gentle` holds back far more on details."""
    import re
    words = set(re.findall(r"[^\W_]+", (text or "").casefold()))
    clauses = len(re.findall(r"[,;.!?\n]+(?=\s*\w)", text or ""))
    detail = len(words) + min(2 * clauses, len(words))
    if gentle:
        return max(.08, .65 ** min(3, missed) / (1 + max(0, detail - 12) / 12))
    return max(.5, 1 / (1 + max(0, detail - 12) / 60)) * .65 ** min(3, missed)


def scope(files, reading):
    parts = [(files.get(k) or {}).get("sha256", "") for k in ("text_encoder", "denoiser")]
    if files.get("text_projection"):                                        # LTX may read through a file of its own
        parts.append(files["text_projection"].get("sha256", ""))
    return hashlib.blake2b("|".join([reading, *parts]).encode(), digest_size=16).hexdigest()


def matching(rows, identity):
    target = np.frombuffer(bytes.fromhex(identity), dtype=np.uint8)
    for row in rows:
        trial = row["rows"].get(ROW)
        if (row["reward"] and np.array_equal(row["rows"].get(SCOPE), target) and isinstance(trial, np.ndarray)
                and trial.shape == (RANK, RANK) and trial.dtype.kind == "f"
                and np.isfinite(trial).all() and np.abs(trial).max() <= 1.):
            yield row, trial


def lessons(rows, identity):
    """(signed reward, trial) of each clip whose rating says something about the reading itself."""
    for row, trial in matching(rows, identity):
        if set(row.get("faults") or {}) not in ({"variability"}, {"adherence"}):
            yield (LIKES.get(row.get("grade"), .25) if row["reward"] > 0 else -1.), trial


def fit(rows, identity):
    """Replay makes changing or forgetting any rating reversible, including delayed ratings."""
    weights = np.zeros((RANK, RANK))
    count = 0
    for reward, trial in lessons(rows, identity):
        # A small, bounded evolution strategy update. Do not reinforce the entire
        # inherited matrix each time an unrelated exploration gets a good score.
        weights = .985 * weights + .32 * reward * trial
        weights /= max(1., np.linalg.norm(weights) / 2.)
        count += 1
    return weights, count


def trust(rows, identity):
    """How much of what the ratings add up to is more than chance, 0 to 1.

    Trials with random signs add up to something even when no rating had anything to do with
    them. Only the part above that expected size counts as taste.
    """
    total, chance = np.zeros((RANK, RANK)), 0.
    for reward, trial in lessons(rows, identity):
        total = .985 * total + reward * trial
        chance = .985 ** 2 * chance + reward ** 2 * float((trial ** 2).sum())
    size = float((total ** 2).sum())
    return max(0., 1. - chance / size) if size > 0 else 0.


def level(rows, identity):
    """The strength ratings have earned, as a share of the maximum. Low until clips are liked, cut at once when a request was missed."""
    amount = START
    for row, _ in matching(rows, identity):
        faults = row.get("faults") or {}
        if row["reward"] > 0:
            amount += (1. - amount) * LIKES.get(row.get("grade"), .25) * .3
        elif faults.get("adherence") or faults.get("motion") in ("missing", "wrong"):
            amount *= .5
        elif faults.get("motion"):
            amount *= .75
        elif not faults and not row.get("axis"):
            amount *= .7                             # other complaints are about the picture or the variety, not about the reading
    return float(np.clip(amount, LEAST, 1.))


def recall_scale(rows, history, identity):
    """Compare the latest rated clip with the preceding five in the same reader scope."""
    from .motion_taste import describe
    target = np.frombuffer(bytes.fromhex(identity), dtype=np.uint8)
    recent = [row for row in rows if np.array_equal(row["rows"].get(SCOPE), target)][-6:]
    if not recent:
        return 1.
    by_job = {r["prompt_id"]: r["rows"].get("motion_v1") for r in history if r.get("prompt_id")}
    tracks = []
    for row in recent:
        track = by_job.get(row.get("prompt_id"))
        if (isinstance(track, np.ndarray) and track.shape == (3, 6, 4, 110) and track.dtype.kind == "f"
                and np.isfinite(track).all() and np.abs(track).max() <= 2.01
                and track[..., 74:].min() >= 0 and track[..., 74:].max() <= 1):
            tracks.append(track)
        elif row is recent[-1]:
            tracks.clear()
    scale = 1.
    if len(tracks) >= 3:
        windows, reliable = describe(np.stack(tracks))
        if reliable[-1]:
            # Require similar timing and magnitude in both camera and local motion.
            difference = (windows[:-1] - windows[-1]).reshape(-1, 4, 2, 4)
            distance = np.linalg.norm(difference, axis=-1).mean(1).max(1)
            repeats = int(((distance < .09) & reliable[:-1]).sum())
            if repeats >= 2:
                scale = max(.25, 1. - .18 * repeats)
    for age, row in enumerate(reversed(recent)):
        if (row.get("faults") or {}).get("variability") == "repetitive":
            scale = min(scale, .30 + .14 * age)
    return scale


def prepare(run, exploration, history):
    identity = scope(run.model_files, run.reading)
    rows = run.taste.rows(KIND)
    weights, count = fit(rows, identity)
    recall = recall_scale(rows, history, identity)
    rng = np.random.default_rng([int(run.seed or 0) % (1 << 64), 8129])
    trial = rng.choice([-1., 1.], size=weights.shape) * (exploration / np.sqrt(RANK))
    return dict(scope=identity, count=count, weights=weights.tolist(), trial=trial.tolist(), recall=recall,
                level=level(rows, identity), trust=trust(rows, identity))


class Reader:
    def __init__(self, run, plan):
        import torch
        self.run = run
        manifest = run.values["sampling_manifest"]
        identity = scope(manifest["model"]["files"], getattr(run.model, "reading", "once"))
        if plan.get("scope") != identity:
            raise ValueError("Reader adapter belongs to a different model or reading")
        self.identity = torch.tensor(list(bytes.fromhex(identity)), dtype=torch.uint8, device="cpu")
        self.count = int(plan["count"])
        weights, self.trial = [torch.tensor(plan[k], device="cpu", dtype=torch.float32) for k in ("weights", "trial")]
        if (any(t.shape != (RANK, RANK) or not torch.isfinite(t).all() for t in (weights, self.trial))
                or weights.norm() > 2.001 or self.trial.abs().max() > .354):
            raise ValueError("Invalid reader adapter weights")
        self.recall, self.level, self.trust = (float(plan.get(k, 1.)) for k in ("recall", "level", "trust"))
        if not all(0 <= x <= 1 for x in (self.recall, self.level, self.trust)):
            raise ValueError("Invalid reader strength")
        self.weights = weights
        self.learning = bool(self.trial.any())
        self.active = self.learning or bool(weights.any())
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
            right = normalize(right, dim=1)
            self.projections = (left.T.to(words.device), (self.weights @ right).to(words.device),
                                (self.trial @ right).to(words.device))
        left, learned, fresh = self.projections
        x = words.float()
        unit = normalize(x, dim=-1)
        features = (unit @ left).tanh()

        def bounded(right):
            response = features @ right
            tangent = response - (response * unit).sum(-1, keepdim=True) * unit
            return tangent / tangent.norm(dim=-1, keepdim=True).clamp_min(1.)

        # Separate budgets so a strong memory cannot consume the exploration allowance.
        delta = self.recall * self.trust * bounded(learned)
        if self.learning:
            share = .5 if self.count else 1.
            delta = (1 - share) * delta + share * bounded(fresh)
        self.scale = self.run.values.get("adapter_scale", 1.)
        delta = .05 * self.scale * self.level * delta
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
        return (f", reader adapter {rows} rows changed, {self.count} rated {label}, reader strength {self.scale * self.level:.0%} "
                f"({self.level:.0%} from ratings, {self.scale:.0%} for this prompt), agreement between ratings {self.trust:.0%}, "
                f"recall {self.recall:.0%}" + ("" if self.learning else " (fixed)"))

    def save(self):
        if self.applied and self.learning:
            self.run.capture(ROW, self.trial)
            self.run.capture(SCOPE, self.identity)
