"""Block influence's screens (`/api/m/block_influence/...`), answered on this computer from the Taste keys' rated rows.

The server records each run's per-block push; the ratings live here, so the depth profile (where the model does its work, whether liked clips
differ from disliked ones) is worked out here. Ported from v5's measure.py, in numpy.
"""

import asyncio
import math

import numpy as np
from aiohttp import web

from . import taste

KIND = "block_influence"
MIN_PER_GROUP = 2           # liked AND disliked before a difference is one
GROUPS = ("liked", "image", "composition", "both")


def _nanmean(m):
    with np.errstate(all="ignore"):
        return np.nanmean(m, axis=0) if len(m) and np.isfinite(m).any() else np.full(m.shape[1:], np.nan)


def _table(vec):
    return {str(i): float(v) for i, v in enumerate(vec) if math.isfinite(float(v))}


def profile(rows) -> dict:
    """Depth profile of a key's rated rows: overall push, each block's share of the total, liked minus disliked, flatness and novelty."""
    rows = [r for r in rows if {"ratio", "raw", "novelty"} <= set(r["rows"])]
    empty = {"used": 0, "overall": {}, "difference": None, "share": {}, "novelty": {}, "mean_novelty": None, "flatness": None, "n_liked": 0, "n_disliked": 0}
    if not rows:
        return empty
    n = len(rows[-1]["rows"]["ratio"])
    rows = [r for r in rows if len(r["rows"]["ratio"]) == n]                    # a different model's rows
    reward = np.array([float(r["reward"]) for r in rows])
    stack = {k: np.stack([np.asarray(r["rows"][k], dtype=np.float64) for r in rows]) for k in ("ratio", "raw", "novelty")}
    mean = lambda name, mask=None: _nanmean(stack[name] if mask is None else stack[name][mask])      # noqa: E731
    overall, raw, novelty = mean("ratio"), mean("raw"), mean("novelty")
    seen = np.isfinite(raw)
    share = _table(raw / raw[seen].sum()) if seen.any() and raw[seen].sum() > 1e-12 else {}
    liked, disliked = reward > 0, reward < 0
    difference = None
    if int(liked.sum()) >= MIN_PER_GROUP and int(disliked.sum()) >= MIN_PER_GROUP:
        difference = _table(mean("ratio", liked) - mean("ratio", disliked))
    vals = raw[np.isfinite(raw)]          # flatness is read on the RAW push: the ratio falls with depth by construction, so a flat model would read as uneven on it
    flat = float(vals.std() / vals.mean()) if len(vals) and abs(float(vals.mean())) > 1e-12 else None
    nov = novelty[np.isfinite(novelty)]
    return {"used": len(rows), "overall": _table(overall), "difference": difference, "share": share, "novelty": _table(novelty),
            "mean_novelty": float(nov.mean()) if len(nov) else None, "flatness": flat, "n_liked": int(liked.sum()), "n_disliked": int(disliked.sum())}


def _group(row):
    reward = float(row["reward"])
    if reward > 0:
        return "liked"
    if reward == 0:
        return None
    return row.get("axis") if row.get("axis") in ("image", "composition") else "both"


def _cosine(a, b):
    d = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(a @ b) / d if d > 1e-12 else 0.0


def groups(rows, shuffles=200, seed=0) -> dict:
    """Do the four groups point in different directions over the block profile? The control reshuffles the labels over the same clips."""
    rows = [r for r in rows if "ratio" in r["rows"]]
    if not rows:
        return {"used": 0, "counts": {}, "cos": {}, "note": "nothing recorded yet"}
    n = len(rows[-1]["rows"]["ratio"])
    rows = [r for r in rows if len(r["rows"]["ratio"]) == n]
    stack = np.stack([np.asarray(r["rows"]["ratio"], dtype=np.float64) for r in rows])
    stack = stack[:, np.isfinite(stack).all(axis=0)]                            # a block some clip never measured is left out of every group
    labels = [_group(r) for r in rows]
    counts = {g: labels.count(g) for g in GROUPS}
    if stack.shape[1] == 0:
        return {"used": len(rows), "counts": counts, "cos": {}, "note": "no block was measured on every clip"}

    def directions(labs):
        means = {}
        for g in GROUPS:
            idx = [i for i, x in enumerate(labs) if x == g]
            if len(idx) >= MIN_PER_GROUP:
                means[g] = stack[idx].mean(axis=0)
        if "liked" not in means:
            return {}
        return {g: means[g] - means["liked"] for g in ("image", "composition", "both") if g in means}

    def cosines(d):
        names = sorted(d)
        return {f"{a} vs {b}": _cosine(d[a], d[b]) for i, a in enumerate(names) for b in names[i + 1:]}

    observed = cosines(directions(labels))
    if not observed:
        return {"used": len(rows), "counts": counts, "cos": {}, "note": "not enough clips in each group yet"}
    rng = np.random.default_rng(seed)
    null = {k: [] for k in observed}
    for _ in range(shuffles):
        perm = rng.permutation(len(labels))
        for k, v in cosines(directions([labels[i] for i in perm])).items():
            null[k].append(v)
    chance = {k: {"mean": sum(v) / len(v), "p95": sorted(v)[int(0.95 * (len(v) - 1))]} for k, v in null.items() if v}
    return {"used": len(rows), "counts": counts, "cos": observed, "chance": chance}


def _switch():
    from engine.modules.block_influence import client as part
    return part


def resolve(key):
    """The key to show: a placeholder ("default") falls back to the key the latest capture went to when it has nothing recorded."""
    if taste.kind_path(key, KIND).exists():
        return key
    latest = taste.latest_key()
    return latest if latest and taste.kind_path(latest, KIND).exists() else key


def state(key, fallback=True) -> dict:
    key = resolve(key) if fallback else key
    rows = taste.load(key, KIND)["rows"]
    prof = profile(rows)
    on = _switch().enabled()
    return {"key": key, "enabled": on, "runs": len(rows), "problem": None if not on or taste.keys() else "no Taste key is set, so nothing is measured or kept: set a Taste key",
            "skipped": len(rows) - prof["used"], "min_per_group": MIN_PER_GROUP, **prof}


def register(table, base: str) -> None:
    base = base + "/api/m/block_influence"

    def key_of(req, body=None):
        raw = (body or {}).get("key") if body else req.rel_url.query.get("key")
        return str(raw or req.rel_url.query.get("key") or "default").strip() or "default"

    def bad(why, status=400):
        return web.json_response({"why": why}, status=status)

    @table.get(base + "/status")
    async def _status(req):
        try:
            return web.json_response(await asyncio.to_thread(state, key_of(req)))
        except ValueError as exc:
            return bad(str(exc))

    @table.get(base + "/groups")
    async def _groups(req):
        try:
            key = resolve(key_of(req))
            found = await asyncio.to_thread(lambda: groups(taste.load(key, KIND)["rows"]))
            return web.json_response({"key": key, "enabled": _switch().enabled(), **found})
        except ValueError as exc:
            return bad(str(exc))

    @table.post(base + "/enabled")
    async def _enabled(req):
        body = await req.json()
        _switch().set_enabled(isinstance(body, dict) and body.get("enabled") is True)
        try:
            return web.json_response(state(key_of(req, body)))
        except ValueError:
            return web.json_response({"enabled": _switch().enabled()})

    @table.post(base + "/clear")
    async def _clear(req):
        body = await req.json()
        try:
            key = key_of(req, body)
            taste.clear_kind(key, KIND)
            return web.json_response(state(key, fallback=False))
        except ValueError as exc:
            return bad(str(exc))

    @table.get(base + "/export")
    async def _export(req):
        try:
            key = key_of(req)
            path = taste.kind_path(key, KIND)
        except ValueError as exc:
            return bad(str(exc))
        if not path.exists():
            return bad(f"nothing recorded yet for {key!r}", 404)
        return web.Response(body=await asyncio.to_thread(path.read_bytes), content_type="application/octet-stream",
                            headers={"Content-Disposition": f'attachment; filename="{key}.block_influence.npz"'})
