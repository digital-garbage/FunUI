"""The Chat tab's history and the model's conversation memory, kept on disk so a restart keeps both.

One small JSON file next to the pack's other user data. It is read once when the module loads and
rewritten after every run; a file that cannot be read or written costs the history, never a run.
"""

import collections
import json
import os
import threading

from core import log
from backend import datadir

FILE = datadir.path() / "enhancer_history.json"
MAX_RUNS = 1000
TEXT = 20000            # the longest text kept per field of a run


def _small(run):
    return {k: (v[:TEXT] if isinstance(v, str) else v) for k, v in run.items()}


def load(runs, convos, keep):
    """Fill `runs` (a deque) and `convos` (an OrderedDict) from the file. `keep`: how many turns a conversation holds."""
    try:
        data = json.loads(FILE.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return
    except OSError as exc:
        n, kept = 0, FILE.with_name(FILE.name + ".unread")
        while kept.exists():
            n += 1
            kept = FILE.with_name(f"{FILE.name}.unread{n}")
        try:
            os.replace(FILE, kept)                     # the next save would write over a file that may be intact: it is set aside
            where = f"; the file was kept as {kept.name}"
        except OSError:
            where = "; the file could not be set aside either, so the next save replaces it"
        log.warning("FunUI Prompt enhancer", f"the chat history could not be read ({exc}){where}; it starts empty")
        return
    except ValueError as exc:
        data, why = None, str(exc)
    else:
        why = "it is not in the expected form"
        if not isinstance(data, dict) or not isinstance(data.get("runs", []), list) or not isinstance(data.get("convos") or {}, dict):
            data = None
    if data is None:
        n = 0
        kept = FILE.with_name(FILE.name + ".broken")
        while kept.exists():
            n += 1
            kept = FILE.with_name(f"{FILE.name}.broken{n}")
        try:
            os.replace(FILE, kept)                     # the next save would write over it: it is kept, under a new name each time
            where = f"; the file was kept as {kept.name}"
        except OSError:
            where = ""
        log.warning("FunUI Prompt enhancer", f"the chat history could not be used ({why}){where}; it starts empty")
        return
    runs.extend(r for r in data.get("runs", []) if isinstance(r, dict))
    for key, state in (data.get("convos") or {}).items():
        if isinstance(state, dict):
            convos[key] = {"summary": str(state.get("summary") or ""), "turns": collections.deque((t for t in (state.get("turns") if isinstance(state.get("turns"), list) else []) if isinstance(t, dict)), maxlen=keep),
                           "seen": {x for x in (state.get("seen") if isinstance(state.get("seen"), list) else []) if isinstance(x, (str, int))}}


def save(runs, convos):
    """Write both, atomically."""
    tmp = FILE.with_suffix(f".{threading.get_ident()}.tmp")           # one file per writer: two saves at once never share it
    try:
        data = {"runs": [_small(r) for r in list(runs)],           # other threads add to these while they are read: a failure here only skips one save
                "convos": {k: {"summary": v["summary"], "turns": list(v["turns"]), "seen": sorted(v["seen"], key=str)} for k, v in list(convos.items())}}
        tmp.write_text(json.dumps(data, ensure_ascii=False, default=str), encoding="utf-8")
        os.replace(tmp, FILE)
    except (OSError, RuntimeError, ValueError, TypeError) as exc:
        try:
            tmp.unlink()
        except OSError:
            pass
        log.once("enhancer:history", log.WARNING, "FunUI Prompt enhancer", f"the chat history could not be saved ({exc})")
