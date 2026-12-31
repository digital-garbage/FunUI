"""Learning features on this computer: their draw when a run is sent, and their record of it when it finishes.

A feature module (SIDE "both" opens the Taste key; a "server" one may also have one) may have a torch-free `client.py` with `KIND` and `prepare(run)`. When a run
is sent, `prepare` reads the Taste key's ratings and returns (learned, capture): `learned` goes into the job
request under `learned.<module>` (the server applies exactly that), `capture` waits here. When the job
finishes, the server's own captures for that module are added and the whole record waits for a rating
under the Taste key (client/taste.py): the one typed in the settings, or `default` while none is.
"""

import base64
import copy
import hashlib
import importlib
import logging
import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional

import numpy as np

from . import taste

log = logging.getLogger(__name__)
_LOCK = threading.Lock()


@dataclass
class PrepareRun:
    id: str
    settings: Dict[str, Any]
    taste: Optional[taste.Handle]
    cond: Any = None
    notes: list = field(default_factory=list)
    prompt: str = ""
    family: str = "h3"                                          # the video model of this run
    size: Dict[str, Any] = field(default_factory=dict)          # the run's width, height and length

    seed: Optional[int] = None
    ideas_only: bool = False                                    # Ideas drops the typed prompt in this run: the video model reads ideas alone
    rewritten: bool = False                                     # the Prompt enhancer is on: the video model will read another text than `prompt`

    reading: str = "once"                                       # how Text reading has the prompt read in this run

    text_reading: dict = field(default_factory=dict)
    timed_text: str = ""
    model_files: dict = field(default_factory=dict)

    def note(self, text: str) -> None:
        self.notes.append(text)


def client_part(module_id: str):
    try:
        return importlib.import_module(f"engine.modules.{module_id}.client")
    except ImportError:
        return None


def decode_array(entry: dict) -> np.ndarray:
    a = np.frombuffer(base64.b64decode(entry["data"]), dtype=np.dtype(entry["dtype"]))
    return a.reshape(entry["shape"]).copy()


def pack_array(a) -> dict:
    """An array as JSON, the way the server sends one: {"dtype", "shape", "data": base64}."""
    a = np.ascontiguousarray(a)
    return {"dtype": a.dtype.str, "shape": list(a.shape), "data": base64.b64encode(a.tobytes()).decode("ascii")}


def pack_judge_rows(rows, names, newest=100):
    """The rated rows' descriptors for each name, for the server to train its small judge on: {name: {"d", "r"}}.
    Only rows that hold the name, and only the latest `newest` (the judge uses no more)."""
    out = {}
    for name in names:
        held = [r for r in rows if str(name) in r["rows"] and r["reward"] != 0]
        if held:
            width = np.asarray(held[-1]["rows"][str(name)]).size                  # rows taught on another model's width cannot join the newest ones
            held = [r for r in held if np.asarray(r["rows"][str(name)]).size == width]
        held = held[-newest:]
        if held:
            out[name] = {"d": pack_array(np.stack([np.asarray(r["rows"][str(name)], dtype=np.float32).reshape(-1) for r in held])),
                         "r": pack_array(np.array([float(r["reward"]) for r in held], dtype=np.float32))}
    return out


def pack_directions(handle, kind, names, strength):
    """The learned direction of each name that has enough ratings (2+ liked and 2+ disliked): ({name: packed fp16 array}, one-line summary)."""
    found, steering, waiting = {}, [], []
    for name in names:
        d, liked, disliked = taste.direction(handle.key, kind, name)
        if d is None:
            waiting.append(f"{name} ({liked}/{disliked})")
        else:
            found[str(name)] = pack_array(d.astype(np.float16))
            steering.append(f"{name} ({liked}/{disliked})")
    parts = []
    if steering:
        parts.append(f"steering {', '.join(steering)} at {strength:g}" if strength > 0 else f"strength 0: learning only at {', '.join(steering)}")
    if waiting:
        parts.append(f"learning, needs 2 liked + 2 disliked at {', '.join(waiting)}")
    return found, f"key {handle.key!r}: " + "; ".join(parts or ["learning"])


def _prompt_file(text: str, family: str = "h3"):
    """Each model reads a prompt in its own way, so each has its own file of it."""
    return taste.prompts_dir() / (hashlib.sha256(text.encode("utf-8")).hexdigest() + ("" if family == "h3" else f"-{family}") + ".npy")


def known_cond(text: str, family: str = "h3"):
    """The pooled prompt an earlier run of this exact prompt text reported, or None."""
    try:
        return np.load(_prompt_file(text, family), allow_pickle=False)
    except (OSError, ValueError):
        return None


def remember_cond(text: str, cond: np.ndarray, family: str = "h3") -> None:
    path = _prompt_file(text, family)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as fh:
        np.save(fh, np.asarray(cond), allow_pickle=False)
    tmp.replace(path)


def prepare(manifest: dict, titles: Optional[Dict[str, str]] = None) -> tuple:
    """-> (manifest to send, pending record, notes). The given manifest is not changed."""
    out = copy.deepcopy(manifest)
    titles = titles or {}
    family = str((manifest.get("model") or {}).get("family") or "h3")
    notes, pending = [], {"key": None, "kinds": {}, "family": family, "prompt": (manifest.get("inputs") or {}).get("prompt") or ""}
    chosen = out.pop("taste", None) or {}
    key = str(chosen.get("key") or "").strip() or taste.DEFAULT
    handle = taste.Handle(key)                          # a bad name is the user's to fix: ValueError says so
    if bool(chosen.get("freeze")) != taste.is_frozen(key):
        taste.set_frozen(key, bool(chosen.get("freeze")))
    pending["key"] = key
    learned = {}
    rewritten = any(s.get("module") == "prompt_enhancer" for s in out.get("plan") or []) and bool(((out.get("settings") or {}).get("prompt_enhancer") or {}).get("enabled"))
    ideas = (out.get("settings") or {}).get("ideas") or {}
    ideas_only = bool(ideas.get("enabled") and ideas.get("use") in ("only", "exaggerate")) and any(s.get("module") == "ideas" for s in out.get("plan") or [])
    text_reading = (out.get("settings") or {}).get("text_reading") or {}
    reading = str(text_reading.get("reading") or "once") if text_reading.get("enabled") else "once"
    streaming = (out.get("settings") or {}).get("streaming") or {}
    for step in list(out.get("plan") or []):
        module_id = step.get("module")
        part = client_part(module_id)
        if part is None or not hasattr(part, "prepare"):
            continue
        title = titles.get(module_id, module_id)
        run = PrepareRun(module_id, dict((out.get("settings") or {}).get(module_id) or {}), handle,
                         known_cond(pending["prompt"], family), prompt=pending["prompt"], family=family, size=dict(out.get("size") or {}), rewritten=rewritten, seed=out.get('seed'), ideas_only=ideas_only,
                         model_files=(out.get("model") or {}).get("files") or {},
                         timed_text=str(streaming.get("timed") or "") if streaming.get("enabled") else "",
                         reading=reading, text_reading=dict(text_reading) if text_reading.get("enabled") else {})
        try:
            got, capture = part.prepare(run)
        except LookupError as exc:                          # needs something the run lacks: off for this run
            out["plan"] = [s for s in out["plan"] if s.get("module") != module_id]
            (out.get("settings") or {}).pop(module_id, None)
            notes.append(f"{title}: {exc}")
            continue
        notes.extend(f"{title}: {n}" for n in run.notes)
        learned[module_id] = got
        if getattr(part, "KIND", None):
            pending["kinds"][module_id] = (part.KIND, dict(capture or {}), {"keep": getattr(part, "KEEP", taste.MAX_ROWS), "mixed": bool(getattr(part, "MIXED", False)), "only": getattr(part, "ONLY", None)})
    if learned:
        out["learned"] = learned
    return out, pending, notes


def finish(job_id: str, pending: Optional[dict], job: dict) -> None:
    """A finished job: the server's captures join this computer's, and the record waits for a rating."""
    if not pending:
        return
    with _LOCK:
        for module_id, entries in (job.get("captures") or {}).items():
            cond = entries.get("cond") if isinstance(entries, dict) else None
            if cond is not None and pending.get("prompt"):
                try:
                    remember_cond(pending["prompt"], decode_array(cond), pending.get("family") or "h3")
                except (KeyError, ValueError, OSError) as exc:
                    log.warning("could not keep the pooled prompt: %s", exc)
        for module_id, entries in (job.get("captures") or {}).items():
            part = client_part(module_id)
            if part is not None and hasattr(part, "received") and isinstance(entries, dict):
                try:
                    part.received(job_id, {n: decode_array(e) for n, e in entries.items()}, pending.get("key"))        # a module that keeps its result apart from the ratings
                except (KeyError, ValueError, TypeError, OSError) as exc:
                    log.warning("result of %s unreadable: %s", module_id, exc)
        for module_id, (kind, rows, how) in pending.get("kinds", {}).items():
            key = pending.get("key")
            if not key:
                continue
            rows = dict(rows)
            for name, entry in ((job.get("captures") or {}).get(module_id) or {}).items():
                try:
                    rows[name] = decode_array(entry)
                except (KeyError, ValueError, TypeError) as exc:
                    log.warning("capture %s of %s unreadable: %s", name, module_id, exc)
            finished = getattr(client_part(module_id), "finished", None)
            if finished is not None:                        # a module may sort out what came back, such as text that belongs to no rating
                rows = finished(taste.Handle(key), rows)
            required = getattr(client_part(module_id), "REQUIRED_CAPTURE", None)
            if required and required not in rows:
                continue
            if required and pending.get("prompt") and "terms_v1" not in rows:
                from .rating_context import signature
                rows["terms_v1"] = signature(pending["prompt"])
            if not rows:
                continue                                    # a module that recorded nothing this run leaves nothing to rate
            # Let a module record a prediction before this clip has a verdict.
            predict = getattr(client_part(module_id), "predict_unrated", None)
            if predict is not None:
                try:
                    rows.update(predict(rows, taste.load(key, kind)["rows"]))
                except (ValueError, TypeError, OSError, ArithmeticError, np.linalg.LinAlgError) as exc:
                    log.warning("prediction skipped for %s: %s", module_id, exc)
            taste.capture(key, kind, rows, prompt_id=job_id, **how)
