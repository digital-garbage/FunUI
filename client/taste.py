"""Taste keys on this computer: named stores of what you liked and disliked, and pairing a run's capture with its rating.

Ported from v5 (modules/system/taste/store.py) to the client, with numpy instead of torch: keys live
with the projects, not on a rented server, so they survive a new rental. Layout:
`<state>/taste/<key>/<kind>.npz` holds the rated rows (`meta`: their JSON, `r<i>.<name>`: what each run
captured); `<kind>.pending.npz` holds the latest run's capture and `<kind>.<job id>.pending.npz` the
earlier runs' of the SAME Generate. Files load with allow_pickle off, so an imported key runs no code.
A key is a folder, so deleting one is one folder and a kind is one file.

A capture waits for a rating until the next Generate starts (`new_generation`), then is forgotten:
nothing is learned from a clip nobody rated. A Generate can be several runs (one per scene that
starts its own run), so every run of the latest Generate waits, each TAGGED with the ComfyUI prompt
id it came from -- rating a clip whose capture was dropped is refused and said, never paired with
the wrong run. Changing your mind on a clip already recorded updates its row instead of adding a
second one.

A run is named by its job id (v5: the ComfyUI prompt id); the API keeps the name `prompt_id`.
"""

import json
import os
import re
import shutil
import tempfile
import threading
import zipfile
import zlib
from pathlib import Path

import numpy as np

from core import log

ROOT = Path.home() / ".funui-client" / "taste"      # the client sets <state>/taste when it starts
_KEY = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9 _.-]{0,63}\Z")
KEY_RULE = "A key name starts with a letter or a digit, does not end with a dot or a space, has at most 64 characters, and holds only Latin letters (a to z), digits, spaces, _ . and -."
_LOCK = threading.RLock()
REWARD = {"liked": 1.0, "disliked": -1.0}
# Each rating's vote shrinks by this per later rating: half the vote sits in the
# last ~7 (v4's RECENCY_DECAY; without it early ratings of one style outvoted a
# new style until out-rated one-for-one).
RECENCY_DECAY = 0.9
# Two liked AND two disliked before a direction exists: one of each is two
# points, not a direction.
MIN_PER_GROUP = 2
MAX_ROWS = 200
FOCUS_ROWS = 2000
DEFAULT = "default"          # the key everything learns under while none is typed
STEERING, IDEAS = "attention_steering", "ideas"
IDEA_ROWS = 2000
MARKED = {STEERING: FOCUS_ROWS, IDEAS: IDEA_ROWS}      # the kinds that learn from marked words and regions, and how many rated rows they keep
AXES = ("image", "composition")  # legacy single-axis feedback
ISSUES = {
    "motion": ("missing", "little", "wrong", "excessive"),
    "composition": ("framing", "placement", "camera", "wrong"),
    "quality": ("blurry", "artifacts", "flicker", "wrong"),
    "adherence": ("missing", "extra", "both"),
    "variability": ("repetitive", "inconsistent"),
}


def valid_faults(faults):
    return isinstance(faults, dict) and bool(faults) and all(
        reason in ISSUES.get(axis, ()) for axis, reason in faults.items())


def valid(key) -> bool:
    return isinstance(key, str) and bool(_KEY.match(key)) and not key.endswith((".", " ")) \
        and not key.lower().endswith(".json")      # `latest.json` lives beside the keys: a key cannot share its name


def _dir(key):
    if not valid(key):
        raise ValueError(f"{key!r} can't be a key name. {KEY_RULE}")
    return ROOT / key


def keys():
    if not ROOT.is_dir():
        return []
    return sorted(p.name for p in ROOT.iterdir() if p.is_dir() and valid(p.name))


def _pack(data):
    """{"rows": [...]} or a pending capture -> arrays for one .npz: the JSON of everything but the arrays, and the arrays."""
    arrays = {}
    if "rows" in data and isinstance(data["rows"], list):
        meta = {k: v for k, v in data.items() if k != "rows"}
        meta["rows"] = []
        for i, row in enumerate(data["rows"]):
            meta["rows"].append({k: v for k, v in row.items() if k != "rows"} | {"names": list(row["rows"])})
            for name, value in row["rows"].items():
                arrays[f"r{i}.{name}"] = np.asarray(value)
        # Stack equal columns in long steering histories to avoid opening
        # thousands of separate zip members on each rating and generation.
        if len(data["rows"]) >= 128 and all("focus" in r["rows"] for r in data["rows"]):
            columns = {}
            for key, value in arrays.items():
                columns.setdefault((key.split(".", 1)[1], value.shape, value.dtype), []).append(key)
            meta["columns"] = {}
            for j, keys in enumerate(columns.values()):
                if len(keys) >= 8:
                    name = f"column{j}"
                    arrays[name] = np.stack([arrays.pop(k) for k in keys])
                    meta["columns"][name] = keys
        meta["kind"] = "rated"
    else:
        meta = {k: v for k, v in data.items() if k != "rows"} | {"names": list(data["rows"]), "kind": "pending"}
        for name, value in data["rows"].items():
            arrays[f"p.{name}"] = np.asarray(value)
    arrays["meta"] = np.array(json.dumps(meta))
    return arrays


def _unpack(z):
    meta = json.loads(str(z["meta"]))
    if meta.pop("kind", None) == "pending":
        names = meta.pop("names")
        return dict(meta, rows={n: z[f"p.{n}"] for n in names})
    grouped = {}
    for name, keys in meta.pop("columns", {}).items():
        column = z[name]
        if len(column) != len(keys):
            raise ValueError("Invalid rating column")
        grouped.update((key, column[i:i+1].reshape(column.shape[1:])) for i, key in enumerate(keys))
    rows = []
    for i, row in enumerate(meta.get("rows", [])):
        names = row.pop("names")
        rows.append(dict(row, rows={n: grouped[key] if (key := f"r{i}.{n}") in grouped else z[key] for n in names}))
    return dict(meta, rows=rows)


def _read(path, default):
    try:
        with np.load(path, allow_pickle=False) as z:
            return _unpack(z)
    except FileNotFoundError:
        return default


def _open(path, default):
    """`_read`, but a damaged file is set aside under another name and said, so it stops neither the other
    ratings nor the next Generate. Its data stays on disk."""
    try:
        return _read(path, default)
    except (ValueError, KeyError, IndexError, TypeError, AttributeError, EOFError, RuntimeError, zipfile.BadZipFile, zlib.error) as exc:
        reason = exc
    with _LOCK:
        try:                       # it may have been replaced with a good one meanwhile
            return _read(path, default)
        except (ValueError, KeyError, IndexError, TypeError, AttributeError, EOFError, RuntimeError, zipfile.BadZipFile, zlib.error):
            pass
        n = 1
        while (aside := path.with_name(f"{path.name}.bad{n if n > 1 else ''}")).exists():
            n += 1
        os.replace(path, aside)
        _loaded.pop(path, None)
    log.alert("FunUI ratings", f"The rating file {path.name} of {path.parent.name} is damaged ({reason}). It was set aside as {aside.name}, and learning there starts again.")
    return default


def _write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as fh:
        np.savez(fh, **_pack(data))
    os.replace(tmp, path)


_loaded = {}


def load(key, kind):
    """Rated rows of a kind. Re-read only when the file changed: features ask at
    the start of every run, and a REINS log is tens of MB."""
    path = _dir(key) / f"{kind}.npz"
    try:
        stamp = path.stat().st_mtime_ns
    except FileNotFoundError:
        return {"rows": []}
    hit = _loaded.get(path)
    if hit is None or hit[0] != stamp:
        hit = _loaded[path] = (stamp, _open(path, {"rows": []}))
    return hit[1]


def is_frozen(key) -> bool:
    """Whether this key's learning is frozen: ratings are still given, but nothing learns from them."""
    try:
        return (_dir(key) / ".frozen").is_file()
    except ValueError:
        return False


def set_frozen(key, frozen):
    """Freeze or thaw a key (a marker file beside its rated rows, so it survives restarts and is the same for every feature)."""
    marker = _dir(key) / ".frozen"
    if frozen:
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text("1")
    else:
        marker.unlink(missing_ok=True)


def latest_key():
    """The key the most recent capture went to, or None."""
    return _read_latest().get("key")


def kind_path(key, kind):
    """Where a kind's rated rows live on disk (it may not exist yet)."""
    return _dir(key) / f"{kind}.npz"


def _files(key, kind):
    """All files of a kind: its rated rows, waiting captures, damaged files set aside, and what it keeps of the user's prompts."""
    folder = _dir(key)
    return [p for p in folder.iterdir() if p.is_file() and p.name.split(".", 1)[0] == kind and not p.name.endswith(".tmp")] if folder.is_dir() else []


def prompts_dir():
    """The encoded form of past prompts, shared by all keys (client.learning keeps them)."""
    return ROOT.parent / "taste-prompts"


def forget_prompts():
    shutil.rmtree(prompts_dir(), ignore_errors=True)


def clear_kind(key, kind):
    """Forget everything one kind keeps under this key, and the encoded prompts. Every Delete in the app that is about one feature ends here."""
    forget_prompts()
    with _LOCK:
        for path in _files(key, kind):
            path.unlink(missing_ok=True)
        _loaded.pop(kind_path(key, kind), None)
        state = _read_latest()
        runs = state.get("runs", {})
        for pid, entry in list(runs.items()):
            if kind in entry.get(key, []):
                entry[key].remove(kind)
                if not entry[key]:
                    del entry[key]
                if not entry:
                    del runs[pid]
        if state:
            _write_latest(state)


def _latest_path():
    return ROOT / "latest.json"


def _write_latest(state):
    """Whole or not at all: a file cut off half way would read as "no run waits for a rating"."""
    ROOT.mkdir(parents=True, exist_ok=True)
    tmp = _latest_path().with_suffix(".tmp")
    tmp.write_text(json.dumps(state))
    os.replace(tmp, _latest_path())


MAX_PENDING = 64          # earlier runs of one Generate kept waiting, per kind
_PID = re.compile(r"\A[A-Za-z0-9_-]{1,80}\Z")      # a prompt id names a file: only plain ones may


def _pending_path(key, kind, prompt_id=None):
    """The latest run's waiting capture (no id), or an earlier run's of the same Generate."""
    return _dir(key) / (f"{kind}.pending.npz" if prompt_id is None else f"{kind}.{prompt_id}.pending.npz")


def _prune_aside(key, kind):
    aside = sorted(_dir(key).glob(f"{kind}.*.pending.npz"), key=lambda p: p.stat().st_mtime_ns)
    for old in aside[:-MAX_PENDING]:
        old.unlink(missing_ok=True)


def capture(key, kind, rows, prompt_id=None, keep=MAX_ROWS, only=None, mixed=False):
    """This run's capture for `kind`, waiting for a rating until the next Generate starts.

    The previous run's capture of the same Generate is kept aside, not overwritten. Kept in the
    dtype given: a banked latent stays half precision. `keep` caps how many rated rows this kind
    holds, oldest dropped first. `only="liked"`: a kind that learns from liked clips alone does not
    bank a disliked one (it could only push the liked ones out under `keep`). `mixed`: its rows are
    legitimately of different shapes (a clip bank is matched by size), so import does not demand one.
    """
    if not rows:
        return
    if not prompt_id:
        raise ValueError("a capture names the run it came from")
    clean = {str(k): np.asarray(v) for k, v in rows.items()}
    with _LOCK:
        latest = _pending_path(key, kind)
        before = _open(latest, None)
        earlier = before.get("prompt_id") if before else None
        if earlier is not None and earlier != prompt_id:
            if _PID.match(str(earlier)):
                os.replace(latest, _pending_path(key, kind, earlier))
        _write(latest, {"prompt_id": prompt_id, "rows": clean, "keep": int(keep), "only": only, "mixed": bool(mixed)})
        _prune_aside(key, kind)
        state = _read_latest()
        runs = state.get("runs", {})
        kinds = runs.setdefault(prompt_id, {}).setdefault(key, [])
        if kind not in kinds:
            kinds.append(kind)
        _write_latest({"key": key, "prompt_id": prompt_id, "runs": runs, "forgot": state.get("forgot", [])})


def _held_by(path, prompt_id):
    """Whether a waiting capture is `prompt_id`'s. An earlier run's carries its id in the name; only the latest
    (`<kind>.pending.npz`) is opened, and one that cannot be read is nobody's (it must not stop the rest going)."""
    if path.name.count(".") > 2:
        return path.name.split(".")[1] == prompt_id
    try:
        return (_read(path, None) or {}).get("prompt_id") == prompt_id
    except Exception:  # noqa: BLE001
        return False


def new_generation(keep=None):
    """A Generate is starting: every capture still waiting for a rating is forgotten, but `keep`'s (the run this
    Generate already queued, which may have captured before this call). -> how many were dropped."""
    with _LOCK:
        dropped = 0
        for key in keys():
            for path in _dir(key).glob("*.pending.npz"):
                if keep is not None and _held_by(path, keep):
                    continue
                path.unlink(missing_ok=True)
                dropped += 1
        state = _read_latest()
        if state:
            runs = state.get("runs", {})
            # remembered so a late rating can say this was why, and only then
            forgot = [*state.get("forgot", []), *(p for p in runs if p != keep)][-256:]
            _write_latest({"key": state.get("key"), "runs": {p: v for p, v in runs.items() if p == keep}, "forgot": forgot})
    return dropped


def _read_latest():
    try:
        return json.loads(_latest_path().read_text())
    except (FileNotFoundError, ValueError):
        return {}


def blind(rows, to):
    """`rows` as a learner that cannot judge the `to` axis sees them: a dislike blamed on
    that axis alone is neutral (reward 0, so it counts as neither liked nor disliked)."""
    if not to:
        return rows
    return [dict(r, reward=0.0) if r.get("axis") == to else r for r in rows]


def _restore_pending(key, kind, prompt_id, rows, keep, only=None, mixed=False):
    """A cleared rating puts the capture back to waiting (until the next Generate), so the clip can be
    rated again. The latest slot if it is free or already this run's, else aside under the prompt id."""
    latest = _pending_path(key, kind)
    held = _open(latest, None)
    if held and held.get("prompt_id") not in (None, prompt_id):
        if not _PID.match(str(prompt_id)):
            return
        latest = _pending_path(key, kind, prompt_id)
    _write(latest, {"prompt_id": prompt_id, "rows": rows, "keep": int(keep), "only": only, "mixed": bool(mixed)})
    _prune_aside(key, kind)


def _valid_position(pair):
    """[which copy, copies in the prompt], where "which" is one index or a list of them."""
    if not isinstance(pair, list) or len(pair) != 2 or type(pair[1]) is not int:
        return False
    at = pair[0] if isinstance(pair[0], list) else [pair[0]]
    return 0 < len(at) <= 4096 and all(type(i) is int and 0 <= i < pair[1] for i in at)


def _marks(faults, marks):
    import hashlib
    reason = (faults or {}).get("adherence")
    result = {}
    if marks is None or not reason:
        return result
    if not isinstance(marks, dict):
        raise ValueError("Invalid target")
    if reason in ("missing", "both") and marks.get("words"):
        words = marks["words"]
        if not isinstance(words, str) or len(words) > 4096:
            raise ValueError("Invalid selection")
        selected = list(dict.fromkeys(w.casefold() for w in re.findall(r"[^\W\d_]+", words)))[:16]
        keys = {w: int.from_bytes(hashlib.blake2b(w.encode(), digest_size=7).digest(), "big") for w in selected}
        result["words"] = list(keys.values())
        positions = marks.get("positions", {})
        if not isinstance(positions, dict):
            raise ValueError("Invalid word positions")
        for word, pair in positions.items():
            if not _valid_position(pair) or word.casefold() not in keys:
                continue
            result.setdefault("positions", {})[str(keys[word.casefold()])] = pair
    if reason in ("extra", "both") and "cell" in marks:
        if type(marks["cell"]) is not int or not 0 <= marks["cell"] < 16:
            raise ValueError("Invalid region")
        result["cell"] = marks["cell"]
    return result


def rate(prompt_id, rating, axis=None, faults=None, marks=None):
    """-> {"recorded": [kinds], "updated": [kinds], "why": str|None}.

    `rating` None clears: the row is removed, nothing is learned from that clip -- and while its
    Generate is still the latest, the capture waits again so it can be rated again.
    A dislike may include either a legacy axis or a map of aspect-specific faults.
    A replacement vote clears any earlier details. Marked words and regions stay while the
    vote still names what they belong to, until `marks` says to clear them.
    """
    if not isinstance(prompt_id, str) or not prompt_id:
        raise ValueError("a rating names the clip it is about (no prompt id was given)")
    if rating is not None and rating not in REWARD:
        raise ValueError(f"{rating!r} is not a rating")
    if faults is not None and (not valid_faults(faults) or rating != "disliked" or axis is not None):
        raise ValueError("Detailed ratings need one valid reason per failed aspect and no legacy axis.")
    if axis is not None and axis not in AXES:
        raise ValueError(f"{axis!r} is not a rating axis")
    if axis is not None and rating != "disliked":
        raise ValueError("only a dislike can name what went wrong")
    targets = _marks(faults, marks)
    out = {"recorded": [], "updated": [], "why": None}

    def save_targets(row):
        previous = row.pop("marks", {})
        reason = (faults or {}).get("adherence")
        if not reason:
            return
        saved = {} if (marks or {}).get("clear") else dict(previous)
        if "words" in targets or reason == "extra":
            saved.pop("positions", None)
        saved.update(targets)
        if reason == "extra":
            saved.pop("words", None)
        if reason == "missing":
            saved.pop("cell", None)
        if saved:
            row["marks"] = saved
        out["saved_marks"] = {"words": len(saved.get("words", [])), "region": "cell" in saved}

    with _LOCK:
        state = _read_latest()
        entry = state.get("runs", {}).get(prompt_id) or {}
        # A clip already recorded: change or remove its row, in every key/kind.
        frozen = {k for k in keys() if is_frozen(k)}
        for key in keys():
            if key in frozen:
                continue
            for path in _dir(key).glob("*.npz"):
                if path.name.endswith(".pending.npz"):
                    continue
                data = _open(path, {"rows": []})
                hit = [r for r in data["rows"] if r.get("prompt_id") == prompt_id]
                if not hit:
                    continue
                if rating is None or (hit[-1].get("only") == "liked" and rating != "liked"):
                    # a liked-only bank holds no dislike: it leaves, and may come back if liked again
                    data["rows"] = [r for r in data["rows"] if r.get("prompt_id") != prompt_id]
                    if path.stem in entry.get(key, []):
                        _restore_pending(key, path.stem, prompt_id, hit[-1]["rows"], hit[-1].get("keep", MAX_ROWS),
                                         hit[-1].get("only"), hit[-1].get("mixed", False))
                else:
                    for r in hit:
                        r["reward"] = REWARD[rating]
                        r.pop("axis", None)
                        r.pop("faults", None)
                        if path.stem in MARKED:
                            save_targets(r)
                        if faults:
                            r["faults"] = faults
                        if axis:
                            r["axis"] = axis
                _write(path, data)
                out["updated"].append(path.stem)
        # A clip that is now liked may still have a liked-only capture waiting.
        if out["updated"] and (rating != "liked" or not entry):
            return out

        if not entry:
            if frozen and all(k in frozen for k in keys()):      # an older clip no key remembers: with every key frozen, nothing may learn from it anywhere
                out["frozen"] = sorted(frozen)
            out["reason"] = "forgotten" if prompt_id in state.get("forgot", []) else "nothing"   # a label the app can act on; `why` is for people
            out["why"] = ("a new Generate started before this clip was rated, and unrated clips are forgotten then"
                          if out["reason"] == "forgotten" else
                          "this run captured nothing: no learning feature acted on it, or the run reused an "
                          "earlier result instead of sampling again")
            if out.get("frozen"):
                out["why"] = "learning is frozen: the rating is kept, but nothing learns from it"
            return out
        if rating is None:
            held = [k for k in entry if k in frozen]
            if held:                                   # a frozen key keeps what it learned: the rating cannot be taken back from it
                out["frozen"] = held
                out["why"] = "learning is frozen for this key, so taking the rating back changes nothing it learned: switch Freeze learning off first"
            return out
        for key, kinds in entry.items():
            if key in frozen:
                out.setdefault("frozen", []).append(key)
                continue
            for kind in kinds:
                where = [_pending_path(key, kind)]
                if _PID.match(str(prompt_id)):
                    where.append(_pending_path(key, kind, prompt_id))
                for pending_path in where:
                    pending = _open(pending_path, None)
                    if pending and pending.get("prompt_id") == prompt_id:
                        break
                else:
                    continue
                shared = load(key, kind)
                data = {**shared, "rows": list(shared.get("rows") or [])}          # a copy: a failed write must not leave a row in the cached one
                keep = int(pending.get("keep", MAX_ROWS))
                if kind in MARKED:
                    keep = max(keep, MARKED[kind])  # includes restored legacy captures
                if pending.get("only") == "liked" and rating != "liked":
                    # nothing here learns from it, but a changed mind may still like it
                    out.setdefault("skipped", []).append(kind)
                    continue
                row = {"prompt_id": prompt_id, "reward": REWARD[rating], "rows": pending["rows"], "keep": keep,
                       "only": pending.get("only"), "mixed": bool(pending.get("mixed"))}
                if faults:
                    row["faults"] = faults
                if axis:
                    row["axis"] = axis
                if kind in MARKED:
                    save_targets(row)
                data["rows"].append(row)
                data["rows"] = data["rows"][-keep:]
                _write(_dir(key) / f"{kind}.npz", data)
                pending_path.unlink(missing_ok=True)
                out["recorded"].append(kind)
                if kind == STEERING:
                    split_ideas(key, newest=True)             # a clip made before Ideas had a record of its own
        if out["updated"]:
            pass                    # the vote did land, so there is nothing to explain
        elif out.get("frozen") and not out["recorded"]:
            out["why"] = "learning is frozen for this key: the rating is kept, but nothing learns from it"
        elif not out["recorded"] and not out.get("skipped"):
            out["why"] = ("this clip's capture was not kept (more runs waited than are kept, or it was "
                          "cleared); nothing was learned")
    return out


# Ideas was a part of Attention steering, and without a typed key each model file had a record of its own. What was learned then moves along.
IDEA_COLUMNS = ("said_v1", "ideas_v2", "ideas_later_v1", "ideas_at_v1", "order_v1")
BOTH = ("cond", "terms_v1", "terms_k1", "scores_k1")           # what both need to know about a clip
MODEL_RECORD = re.compile(r"\AH3-focus-[0-9a-f]{20}\Z")


def _names(path):
    """The names of what the rows of a file hold, read without its arrays."""
    try:
        with np.load(path, allow_pickle=False) as z:
            return {n for row in json.loads(str(z["meta"])).get("rows", []) for n in row.get("names", [])}
    except (OSError, ValueError, KeyError, TypeError, AttributeError, EOFError, zipfile.BadZipFile, zlib.error):
        return set()                       # a damaged file is dealt with where it is read


def _joined(older, newer):
    """The rows of both, a clip that is in both once, no more than are kept."""
    have = {r["prompt_id"] for r in newer}
    rows = [r for r in older if r["prompt_id"] not in have] + newer
    return rows[-max([MAX_ROWS, *(int(r.get("keep") or 0) for r in rows)]):]


def split_ideas(key, newest=False):
    """Give Ideas what Attention steering's rows know about them. `newest`: the row was rated just now. -> how many rows moved."""
    import hashlib
    with _LOCK:
        folder, path = _dir(key), kind_path(key, STEERING)
        for name in ("phrases", "order", "scenes"):
            old, new = folder / f"{STEERING}.{name}.json", folder / f"{IDEAS}.{name}.json"
            if old.is_file():
                old.unlink() if new.exists() else os.replace(old, new)
        (folder / f"{STEERING}.words.json").unlink(missing_ok=True)
        if not path.is_file() or not _names(path) & {*IDEA_COLUMNS, "ideas_v1"}:
            return 0
        data, moved, left = _open(path, {"rows": []}), [], []
        for row in data["rows"]:
            held = row["rows"]
            own = {n: held[n] for n in IDEA_COLUMNS if n in held}
            rest = {n: v for n, v in held.items() if n not in IDEA_COLUMNS and n != "ideas_v1"}
            if own:
                moved.append({**row, "keep": IDEA_ROWS, "rows": {**own, **{n: held[n] for n in BOTH if n in held}}})
            drawn = [np.asarray(held[n]).tobytes() for n in ("ideas_v1", "ideas_v2", "order_v1") if n in held]
            if drawn:                      # two clips are only compared when they had the same ideas
                rest["ideas_had_v1"] = np.frombuffer(hashlib.blake2b(b"/".join(drawn), digest_size=16).digest(), dtype=np.uint8)
            left.append({**row, "rows": rest})
        have = list(load(key, IDEAS)["rows"])
        if moved:
            _write(kind_path(key, IDEAS), {"rows": _joined(have, moved) if newest else _joined(moved, have)})
        _write(path, {**data, "rows": left})
        return len(moved)


def _joined_json(name, old, new):
    """Two lists of what a kind keeps of prompts as one, the newer entries last."""
    if name == "order":
        seen = {(a, b): n for a, b, n in old}
        for a, b, n in new:
            seen[a, b] = max(n, seen.get((a, b), 0))
        return [[a, b, n] for (a, b), n in seen.items()]
    have = {tuple(x) for x in new}
    return [x for x in old if tuple(x) not in have] + new


def join_model_records():
    """Move the records kept for single model files into the default key. A record goes only once everything in it is there. -> how many went."""
    done = 0
    with _LOCK:
        for old in sorted((k for k in keys() if MODEL_RECORD.match(k)), key=lambda k: _dir(k).stat().st_mtime_ns):
            try:
                split_ideas(old)
                _join(old)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                log.alert("FunUI ratings", f"What was learned for one model file could not be moved to the Taste key {DEFAULT} ({exc}). It stays where it is.")
                continue
            done += 1
    return done


def _join(old):
    folder = _dir(old)
    _dir(DEFAULT).mkdir(parents=True, exist_ok=True)
    for path in sorted(folder.glob("*.npz")):
        kind = path.name.split(".", 1)[0]
        if path.name.endswith(".pending.npz"):
            waiting = _open(path, None)
            if waiting and _PID.match(str(waiting.get("prompt_id"))):
                _write(_pending_path(DEFAULT, kind, waiting["prompt_id"]), waiting)
            continue
        data = _open(path, {"rows": []})
        have = load(DEFAULT, kind)
        _write(kind_path(DEFAULT, kind), {**data, **have, "rows": _joined(data["rows"], list(have["rows"]))})
    for path in folder.glob("*.json"):
        target = _dir(DEFAULT) / path.name
        try:
            old_list, new_list = json.loads(path.read_text(encoding="utf-8")), json.loads(target.read_text(encoding="utf-8")) if target.is_file() else []
        except ValueError:
            continue                       # unreadable for its feature too
        tmp = target.with_suffix(".tmp")
        tmp.write_text(json.dumps(_joined_json(path.name.split(".")[1], old_list, new_list), ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, target)
    for path in folder.glob("*.bad*"):         # damaged files that were set aside
        os.replace(path, _dir(DEFAULT) / f"{path.name}.{old[-6:]}")
    state = _read_latest()
    if state:
        for entry in state.get("runs", {}).values():
            if old in entry:
                entry[DEFAULT] = list(dict.fromkeys([*entry.get(DEFAULT, []), *entry.pop(old)]))
        if state.get("key") == old:
            state["key"] = DEFAULT
        _write_latest(state)
    shutil.rmtree(folder)
    for path in [p for p in _loaded if p.parent == folder]:
        _loaded.pop(path)


def bring_up_to_date():
    """Once when the app starts."""
    join_model_records()
    for key in keys():
        split_ideas(key)


def counts(key, kind, name=None):
    """(liked, disliked) rows for a kind, optionally only rows holding `name`."""
    rows = [r for r in load(key, kind)["rows"] if name is None or str(name) in r["rows"]]
    return (sum(r["reward"] > 0 for r in rows), sum(r["reward"] < 0 for r in rows))


def direction(key, kind, name):
    """-> (unit vector | None, n_liked, n_disliked).

    Recency-weighted mean(liked) - mean(disliked) over the rows holding `name`,
    split by the SIGN of the rating only. Raw rows, not normalised: a hidden
    state's magnitude carries content (v4's trajectory-probe lesson).
    """
    name = str(name)
    rows = [r for r in load(key, kind)["rows"] if name in r["rows"]]
    aged = [(r["rows"][name], r["reward"], RECENCY_DECAY ** (len(rows) - 1 - i))
            for i, r in enumerate(rows)]
    liked = [(d, a) for d, w, a in aged if w > 0]
    disliked = [(d, a) for d, w, a in aged if w < 0]
    if len(liked) < MIN_PER_GROUP or len(disliked) < MIN_PER_GROUP:
        return None, len(liked), len(disliked)

    def wmean(group):
        ds = np.stack([np.asarray(d, dtype=np.float32) for d, _ in group])
        a = np.array([a for _, a in group], dtype=np.float32)
        return (ds * a.reshape(-1, *([1] * (ds.ndim - 1)))).sum(0) / a.sum()

    diff = wmean(liked) - wmean(disliked)
    norm = float(np.linalg.norm(diff))
    if not np.isfinite(norm) or norm <= 1e-8:
        return None, len(liked), len(disliked)
    return diff / norm, len(liked), len(disliked)


def _forget_key_runs(key):
    """The key's waiting runs died with its folder; other keys' runs stay ratable."""
    state = _read_latest()
    if not state:
        return
    runs = {}
    for pid, per_key in state.get("runs", {}).items():
        left = {k: v for k, v in per_key.items() if k != key}
        if left:
            runs[pid] = left
    state["runs"] = runs
    if state.get("key") == key:
        state["key"] = None
    _write_latest(state)


def delete(key):
    forget_prompts()
    with _LOCK:
        shutil.rmtree(_dir(key), ignore_errors=True)
        _forget_key_runs(key)


# --- moving a key between machines -------------------------------------------
#
# A key is a folder of `<kind>.npz` files, so exporting is a zip of them. Importing reads a zip a
# stranger may have made: only plainly named `.npz` files, bounded in count and size, each one
# loadable with allow_pickle off (no pickled code) before anything touches the real folder.

_KIND_FILE = re.compile(r"\A[A-Za-z0-9_]{1,48}\.npz\Z")
MAX_FILES = 64
MAX_BYTES = 4 * 1024 ** 3


def export_key(key, out_path):
    """Zip `key`'s rated rows into `out_path` (waiting captures are not part of what was learned)."""
    folder = _dir(key)
    if not folder.is_dir():
        raise ValueError(f"there is no taste key called {key!r}")
    with _LOCK:
        found = [p for p in sorted(folder.glob("*.npz")) if _KIND_FILE.match(p.name)]
        if not found:
            raise ValueError(f"{key!r} has not learned anything yet: there is nothing to export")
        with zipfile.ZipFile(out_path, "w", zipfile.ZIP_STORED) as zf:
            for path in found:
                zf.write(path, path.name)
    return out_path


def _sound_rows(data):
    """True when `data` is what the learners consume: a dict of rated rows, each with a number
    for a reward and tensors for what was captured. Loading it safely is not enough -- a row of
    the wrong shape would break every later rating."""
    if not isinstance(data, dict) or not isinstance(data.get("rows"), list):
        return False
    shapes = {}
    for row in data["rows"]:
        if not isinstance(row, dict) or isinstance(row.get("reward"), bool) or not isinstance(row.get("reward"), (int, float)):
            return False
        if not isinstance(row.get("prompt_id"), str) or not row["prompt_id"]:
            return False
        if row.get("axis") not in (None, *AXES):
            return False
        if "faults" in row and (not valid_faults(row["faults"]) or row.get("axis") or row["reward"] >= 0):
            return False
        if "marks" in row:
            marks = row["marks"]
            if not isinstance(marks, dict) or not (row.get("faults") or {}).get("adherence"):
                return False
            words = marks.get("words", [])
            if not isinstance(words, list) or len(words) > 16 or any(type(w) is not int or not 0 < w < 2**56 for w in words):
                return False
            positions = marks.get("positions", {})
            if not isinstance(positions, dict) or any(k not in set(map(str, words)) or not _valid_position(v)
                                                      for k, v in positions.items()):
                return False
            if "cell" in marks and (type(marks["cell"]) is not int or not 0 <= marks["cell"] < 16):
                return False
        captured = row.get("rows")
        if not isinstance(captured, dict) or not all(isinstance(v, np.ndarray) and v.dtype.kind in "fiub" for v in captured.values()):
            return False
        # What is stacked later must agree: one name, one shape (a key trained across two model
        # families would otherwise abort every sampling that reads it).
        if row.get("mixed") is True:
            continue                                  # a clip bank: rows of different sizes are the point
        for name, v in captured.items():
            if name == "ideas_v1":                    # nothing reads it any more, and it had no fixed size
                continue
            if shapes.setdefault(name, tuple(v.shape)) != tuple(v.shape):
                return False
    return True


def import_key(key, zip_path, overwrite=False):
    """-> number of kinds imported. FileExistsError if `key` exists and `overwrite` is off."""
    dest = _dir(key)
    try:
        zf = zipfile.ZipFile(zip_path)
    except zipfile.BadZipFile as exc:
        raise ValueError("that is not an exported taste key (not a zip file)") from exc
    with zf:
        infos = zf.infolist()
        if not infos or len(infos) > MAX_FILES:
            raise ValueError(f"an exported key holds 1 to {MAX_FILES} files, this has {len(infos)}")
        for info in infos:
            if not _KIND_FILE.match(info.filename):
                raise ValueError(f"{info.filename!r} is not part of a taste key")
        if sum(i.file_size for i in infos) > MAX_BYTES:
            raise ValueError("that key is larger than 4 GB")
        ROOT.mkdir(parents=True, exist_ok=True)
        stage = Path(tempfile.mkdtemp(prefix=".import-", dir=ROOT))
        try:
            for info in infos:
                target = stage / info.filename
                try:
                    with zf.open(info) as src, open(target, "wb") as out:
                        shutil.copyfileobj(src, out)
                except (zipfile.BadZipFile, zlib.error, RuntimeError, NotImplementedError, EOFError) as exc:
                    raise ValueError(f"{info.filename} cannot be read from the zip ({type(exc).__name__}): "
                                     f"it is damaged, encrypted or compressed in an unsupported way") from exc
                try:
                    data = _read(target, None)
                except Exception as exc:                     # noqa: BLE001
                    raise ValueError(f"{info.filename} is not a readable taste file ({type(exc).__name__})") from exc
                if not isinstance(data, dict) or not isinstance(data.get("rows"), list):
                    raise ValueError(f"{info.filename} does not hold rated rows of the shape FunUI reads")
                if not _sound_rows(data):
                    raise ValueError(f"{info.filename} does not hold rated rows of the shape FunUI reads")
            with _LOCK:
                if dest.exists():
                    if not overwrite:
                        raise FileExistsError(key)
                    held = is_frozen(key)
                    shutil.rmtree(dest)
                    if held:
                        (stage / ".frozen").write_text("1")          # replacing what a key learned does not switch its Freeze off
                os.replace(stage, dest)
                # Anything waiting to be rated under this name died with the old folder.
                _forget_key_runs(key)
                split_ideas(key)                      # a key exported while Ideas was a part of Attention steering
                return len(infos)
        finally:
            shutil.rmtree(stage, ignore_errors=True)


# --- what learning features see -----------------------------------------------

class Greedy:
    """Stands in for `random` when learning is frozen: no draw, no wobble, each choice is the best known one.
    A Beta draw becomes its mean, a Gaussian jitter its centre, and `random()` never falls below an exploration chance."""

    @staticmethod
    def betavariate(alpha, beta):
        return alpha / (alpha + beta)

    @staticmethod
    def gauss(mu=0.0, sigma=1.0):
        return mu

    @staticmethod
    def random():
        return 1.0


GREEDY = Greedy()


class Handle:
    """One key, as a learning feature's client part sees it when a run is sent."""

    def __init__(self, key):
        if not valid(key):
            raise ValueError(f"{key!r} can't be a key name. {KEY_RULE}")
        self.key = key

    @property
    def frozen(self):
        return is_frozen(self.key)

    def rows(self, kind, blind_to=None):
        """Every rated row of `kind`, oldest first: {"reward", "rows", "prompt_id"}."""
        return blind(load(self.key, kind)["rows"], blind_to)

    def rng(self):
        import random
        return GREEDY if self.frozen else random


# What each kind of learning is for, for the Files panel. Kinds are written by modules; an unknown kind shows its name.
KIND_INFO = {
    "attention_steering": ("Attention steering", "Prompt and previous-frame focus tried on rated clips"),
    "ideas": ("Ideas", "Phrases from your prompts, and which ideas were in liked and disliked clips"),
    "shot_camera": ("Movement infusion", "Camera moves, views and words your prompts and ratings taught"),
    "attention_bandit": ("Attention explorer", "Which attention changes per depth group were liked or disliked"),
    "output_guidance": ("Taste guidance, finish only", "What the finished clips of liked and disliked runs looked like"),
    "trajectory_guidance": ("Taste guidance", "What each quarter of liked and disliked runs looked like"),
    "late_branch": ("Late-branch guidance", "How strong a push was tried, and whether it was liked"),
    "decisiveness": ("Decisiveness", "How committed a run was, and whether it was liked"),
    "stas": ("Massive-activation steering", "How strong a boost was tried, and whether it was liked"),
    "shot_memory": ("Shot memory", "The coarse layout of the starting noise of liked and disliked shots"),
    "prompt_taste": ("Taste slider and prompt nudge", "The pooled words of liked and disliked prompts"),
    "velocity": ("Velocity bias", "The motion of liked clips at the step where the structure forms"),
    "q_steer": ("Taste attention", "The average picture query, before position rotation, at every block, for liked and disliked runs"),
    "reins": ("Taste steering (REINS)", "The average picture row at every block, for liked and disliked runs"),
    "echoshift": ("EchoShift", "Clips you liked and disliked, so a run can steer away from the disliked ones"),
    "first_step": ("First-step seed search", "What the first denoising step looked like in liked and disliked runs"),
    "block_influence": ("Block influence", "How hard each model block pushes the picture, for liked and disliked clips"),
}
_KIND = re.compile(r"\A[a-z][a-z0-9_]{0,63}\Z")


def key_kinds(key):
    """-> [{kind, title, hint, bytes}] for every kind a key holds (pending captures count toward their kind)."""
    folder = _dir(key)
    if not folder.is_dir():
        return []
    found = {}
    for path in folder.iterdir():
        kind = path.name.split(".", 1)[0]
        if path.is_file() and _KIND.match(kind) and not path.name.endswith(".tmp"):
            found[kind] = found.get(kind, 0) + path.stat().st_size
    out = []
    for kind in sorted(found):
        title, hint = KIND_INFO.get(kind, (kind, "Learned from ratings"))
        entry = {"kind": kind, "title": title, "hint": hint, "bytes": found[kind]}
        if kind in MARKED:
            path = kind_path(key, kind)
            if path.is_file():
                rows = load(key, kind)["rows"]
                if not path.is_file():                 # it was damaged, and is set aside now
                    out.append(entry)
                    continue
                entry.update(file=path.name, fileBytes=path.stat().st_size, ratings=len(rows))
                if kind == STEERING:
                    entry.update(observations=sum("paths_v1" in r["rows"] for r in rows),
                                 trajectories=sum("motion_v1" in r["rows"] for r in rows),
                                 forecasts=sum("forecast_v1" in r["rows"] for r in rows))
        out.append(entry)
    return out
