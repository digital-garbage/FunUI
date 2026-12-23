"""The training run in progress, and the record of finished ones.

One run at a time. The trainer reports each step here; the page polls `snapshot(since)` for the loss curve. A finished run is written to
`<folder>/<id>.json` so its curve can be looked at, and compared, later. A paused one is kept in `<folder>/paused.json`, so it can be carried on
after the server restarted; a run that is cut off goes back to its last pause, or to the last copy it saved on the way.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
import uuid
from pathlib import Path

log = logging.getLogger(__name__)

UNDER_WAY = "under_way"         # a file in the records' folder while a run is going on, for the control process: it gives the server time to pause it

MAX_KEPT_LOSSES = 4000          # a saved run keeps a thinned curve: a 100000 step run is not a 100000 number file
ID = re.compile(r"\A[0-9a-f]{12}\Z")
IDLE = {"state": "idle", "run": "", "set": "", "name": "", "step": 0, "total": 0, "started": 0.0, "message": "", "error": "",
        "lora": "", "samples": [], "settings": {}, "paused": None, "banked": None}


def thin(values, keep: int = MAX_KEPT_LOSSES) -> list:
    """At most `keep` numbers, evenly spread, the last one always kept."""
    if len(values) <= keep:
        return list(values)
    stride = len(values) / keep
    out = [values[int(i * stride)] for i in range(keep - 1)]
    return out + [values[-1]]


def _average(values):
    real = [v for v in values if v is not None]
    return round(sum(real) / len(real), 2) if real else None


class RunBook:
    def __init__(self, folder: Path, resumable=lambda run: True):
        """`resumable(run)`: whether that run's saved state is still there."""
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.now: dict = dict(IDLE)
        self.loss: list = []
        self.secs: list = []           # seconds each step took; None for the first step after a (re)start, which also loads the model
        self.before = 0.0              # seconds spent by the earlier parts of this run (before it was paused and carried on)
        self.cold = True
        self.stop = False
        self.pause = False
        self.waiting = self.folder / "paused.json"
        self.mark = self.folder / UNDER_WAY
        self.mark.unlink(missing_ok=True)
        self._take_back(resumable)

    def _take_back(self, resumable) -> None:
        try:
            kept = json.loads(self.waiting.read_text(encoding="utf-8"))
            now = {k: kept["now"][k] for k in IDLE}
            if now["state"] != "paused" or not resumable(now["run"]):
                raise ValueError("nothing to carry on")
            self.now, self.loss, self.secs, self.before = now, list(kept["loss"]), list(kept["times"]), float(now["banked"] or 0)
        except FileNotFoundError:
            pass
        except (OSError, ValueError, KeyError, TypeError):
            self.waiting.unlink(missing_ok=True)

    def back_to_pause(self) -> bool:
        """A run being carried on that has not learned anything new goes back to the pause it came from. False when there is none."""
        with self.lock:
            run = self.now["run"]
            self._take_back(lambda kept: kept == run)
            if self.now["state"] != "paused":
                return False
            self.mark.unlink(missing_ok=True)
            return True

    # --- a run
    def begin(self, set_name: str, name: str, total: int, settings: dict, resume: dict | None = None) -> str:
        """Start a record. `resume` ({"run", "loss", "times", "seconds"}) carries on a paused run: same record, same curve, the steps and the time counting on."""
        with self.lock:
            self.stop = self.pause = False
            self.cold = True
            self.loss.clear()
            self.secs.clear()
            self.now.clear()
            self.before = float((resume or {}).get("seconds") or 0)
            if resume:
                self.loss.extend(float(v) for v in resume.get("loss") or [])
                times = list(resume.get("times") or [])[:len(self.loss)]
                self.secs.extend(None if t is None else float(t) for t in times + [None] * (len(self.loss) - len(times)))
            self.now.update(IDLE, state="training", run=(resume or {}).get("run") or uuid.uuid4().hex[:12], step=len(self.loss), set=set_name,
                            name=name, total=int(total), started=time.time(), settings=dict(settings),
                            message="Loading the model and the training data")
            try:
                self.mark.touch()
            except OSError:
                pass                                         # only a hurried exit is worse off
            return self.now["run"]

    def step(self, loss: float, seconds: float | None = None) -> None:
        with self.lock:
            if self.now["state"] == "training":
                self.loss.append(float(loss))
                self.secs.append(None if self.cold or seconds is None else round(float(seconds), 3))
                self.cold = False
                self.now["step"] = len(self.loss)
                self.now["message"] = ""

    def say(self, message: str, state: str | None = None) -> None:
        log.info("training: %s", message)
        with self.lock:
            self.now["message"] = message
            if state and self.now["state"] not in ("done", "error", "stopped"):
                self.now["state"] = state

    def losses(self) -> list:
        with self.lock:
            return list(self.loss)

    def times(self) -> list:
        with self.lock:
            return list(self.secs)

    def _spent(self) -> float:
        if self.now.get("banked") is not None:
            return self.now["banked"]
        return self.before + (time.time() - self.now["started"] if self.now.get("started") else 0.0)

    def spent(self) -> float:
        with self.lock:
            return self._spent()

    def paused(self, reason: str, step: int, preview: str, checkpoint: bool = True) -> None:
        """The run waits: its state is on disk, and the models are let go so a preview can use the card. `reason`: user or preview."""
        with self.lock:
            if self.now["state"] != "training":
                return
            self.now.update(banked=self._spent(), state="paused", message="",
                            paused={"reason": reason, "step": int(step), "preview": preview, "checkpoint": bool(checkpoint)})
            if self._note(self.now):
                self.mark.unlink(missing_ok=True)

    def _note(self, now: dict) -> bool:
        """Under the lock: write the pause down for the next start of the server."""
        tmp = self.waiting.with_suffix(".tmp")
        try:
            tmp.write_text(json.dumps({"now": now, "loss": self.loss, "times": self.secs}), encoding="utf-8")
            tmp.replace(self.waiting)
            return True
        except OSError as exc:
            log.warning("the paused training could not be noted, so it cannot be carried on after a restart: %s", exc)
            return False

    def bank(self, step: int, lora: str) -> None:
        """The training goes on, and its state at this step is on disk: a server that is cut off later starts with this training paused here."""
        with self.lock:
            if self.now["state"] == "training":
                self._note({**self.now, "banked": self._spent(), "state": "paused", "message": "",
                            "paused": {"reason": "user", "step": int(step), "preview": lora, "checkpoint": True}})

    def request_pause(self) -> bool:
        with self.lock:
            if self.now["state"] != "training":
                return False
            self.pause = True
            self.now["message"] = "Pausing"
            return True

    def pause_requested(self) -> bool:
        return self.pause

    def finish(self, state: str, lora: str = "", error: str = "") -> None:
        """state: done, stopped (the person stopped it) or error. Writes the run's record."""
        with self.lock:
            if self.now["run"] == "" or self.now["state"] in ("done", "error", "stopped"):
                return
            spent = self._spent()
            self.now.update(state=state, lora=lora, error=error, message="", paused=None, banked=spent)
            record = {k: self.now.get(k) for k in ("run", "set", "name", "total", "started", "settings", "lora", "samples", "error")}
            self.waiting.unlink(missing_ok=True)
            self.mark.unlink(missing_ok=True)
            record.update(state=state, steps=len(self.loss), seconds=round(spent, 1), step_seconds=_average(self.secs),
                          final_loss=self.loss[-1] if self.loss else None, loss=thin(self.loss), times=thin(self.secs))
        try:
            (self.folder / f"{record['run']}.json").write_text(json.dumps(record), encoding="utf-8")
        except OSError:
            pass                                          # the run is over either way; the history just lacks it

    def snapshot(self, since: int = 0) -> dict:
        with self.lock:
            since = max(0, min(int(since), len(self.loss)))
            return {**{k: v for k, v in self.now.items() if k not in ("settings", "banked")}, "loss": self.loss[since:], "loss_from": since,
                    "times": self.secs[since:], "step_seconds": _average(self.secs),
                    "last_step_seconds": next((t for t in reversed(self.secs) if t is not None), None),
                    "elapsed": round(self._spent(), 1) if self.now["started"] else 0}

    def state(self) -> str:
        with self.lock:
            return self.now["state"]

    # --- history
    def history(self) -> list:
        out = []
        for p in self.folder.glob("*.json"):
            if not ID.match(p.stem):
                continue
            try:
                r = json.loads(p.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if isinstance(r, dict):
                out.append({k: r.get(k) for k in ("run", "set", "name", "state", "steps", "total", "seconds", "final_loss", "started", "lora")})
        return sorted(out, key=lambda r: r.get("started") or 0, reverse=True)

    def record(self, run_id: str):
        if not ID.match(str(run_id)):
            return None
        try:
            r = json.loads((self.folder / f"{run_id}.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return r if isinstance(r, dict) else None

    def forget(self, run_id: str) -> bool:
        if not ID.match(str(run_id)):
            return False
        path = self.folder / f"{run_id}.json"
        if not path.is_file():
            return False
        path.unlink()
        return True

    def request_stop(self) -> bool:
        """Ask the running training to end at its next step. False when nothing is training. A paused run simply ends."""
        with self.lock:
            if self.now["state"] == "paused":
                ended = True
            elif self.now["state"] != "training":
                return False
            else:
                ended = False
                self.stop = True
                self.now["message"] = "Stopping"
        if ended:
            self.finish("stopped")
        return True

    def stop_requested(self) -> bool:
        return self.stop
