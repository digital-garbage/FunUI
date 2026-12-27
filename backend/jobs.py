"""The job queue: frozen requests run one at a time, in an order the person can change.

A job is its manifest (frozen when it arrives) plus a state: queued, running,
done, failed or cancelled. The queue lives on disk, so a restart keeps every
waiting job; a job that was running when the server stopped is marked failed,
never silently rerun. The same manifest is the same job: sending it again
returns the job that already exists, and a finished one keeps its results
until the code changes: after an update it is made again.
"""

from core import log_policy

import json
import logging
import os
import sys
import threading
import time
import traceback
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from shared import manifest as manifest_mod

log = logging.getLogger(__name__)

STATES = ("queued", "running", "done", "failed", "cancelled")
FINAL = ("done", "failed", "cancelled")
KEEP_FINISHED = 200
KEEP_CAPTURES = 8                    # the newest finished jobs that still hold what their modules captured (megabytes each): the app takes it when the run ends


class _Stop(Exception):
    pass


class Cancelled(Exception):
    """Raised inside a run when its job is cancelled."""


class Paused(RuntimeError):
    """New jobs are refused for now (the server is restarting)."""


class JobFailed(Exception):
    """A failure a run reports with its own stage and reason. `refused`: a module said what to change (it did not break).
    `results`: what was finished before the failure and is worth keeping."""

    def __init__(self, reason: str, stage: str = "", module: str = "", refused: bool = False):
        super().__init__(reason)
        self.reason, self.stage, self.module, self.refused = reason, stage, module, refused
        self.results: Dict[str, List[str]] = {}


def _describe(manifest) -> str:
    """What a job is, in one line for the log: the model, the size and the steps (never the prompt)."""
    try:
        model, size, steps = manifest.get("model") or {}, manifest.get("size") or {}, (manifest.get("sampling") or {}).get("steps")
        mods = [m.get("module") for m in manifest.get("plan") or [] if isinstance(m, dict) and m.get("module")]
        return (f"{model.get('family', '?')} {model.get('mode', 'baseline')}, {size.get('width')}x{size.get('height')}, {size.get('length')} frames"
                + (f", {steps} steps" if steps else "") + (f", with {', '.join(dict.fromkeys(mods))}" if mods else ""))
    except Exception:                                 # noqa: BLE001 -- a line for the log must never stop a job
        return "a job"


@dataclass
class Job:
    id: str
    manifest: Dict[str, Any]
    state: str = "queued"
    created: float = field(default_factory=time.time)
    started: Optional[float] = None
    finished: Optional[float] = None
    progress: Dict[str, int] = field(default_factory=dict)
    results: Dict[str, List[str]] = field(default_factory=dict)
    error: Optional[Dict[str, str]] = None
    memory: Dict[str, Any] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)       # what the job's modules did, or why they did less
    captures: Dict[str, Dict[str, dict]] = field(default_factory=dict)    # module id -> what it kept of the run, for ratings
    briefing: Optional[Dict[str, str]] = None            # a question a module asks the person while the run waits: {id, question}
    code: str = ""                                       # the commit it was made on
    cut: bool = False                                    # a soft Stop ended it early: its result is only the part that was finished
    partial: Optional[Dict[str, Any]] = None             # a growing result while the run goes on (a streamed video): {kind, sha, frames, total, n}; the finished result replaces it

    def to_public(self, with_manifest: bool = False) -> dict:
        out = {"id": self.id, "state": self.state, "created": self.created, "started": self.started,
               "finished": self.finished, "progress": dict(self.progress), "results": dict(self.results),
               "error": self.error, "memory": dict(self.memory), "notes": list(self.notes),
               "captures": self.captures, "briefing": self.briefing, "partial": self.partial}
        if with_manifest:
            out["manifest"], out["code"], out["cut"] = self.manifest, self.code, self.cut
        return out

    @classmethod
    def from_dict(cls, d: dict) -> "Job":
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})


def _saved(state: Path, states: tuple):
    """(file, what it holds) of the saved jobs in these states, for the control process while no worker runs."""
    for path in sorted((Path(state) / "jobs").glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue                                     # the next start sets it aside
        if isinstance(data, dict) and data.get("state") in states:
            yield path, data


def left_running(state: Path) -> bool:
    """Whether the worker that just left was making something."""
    return any(True for _ in _saved(state, ("running",)))


def drop_saved(state: Path) -> int:
    """Cancel every saved job that waits or runs: the person chose to drop them and the worker that held them was ended. -> how many"""
    n = 0
    for path, data in _saved(state, ("queued", "running")):
        tmp = path.with_name(path.name + ".tmp")
        try:
            tmp.write_text(json.dumps({**data, "state": "cancelled", "finished": time.time(), "partial": None}), encoding="utf-8")
            os.replace(tmp, path)
            n += 1
        except OSError as exc:
            log.warning("The saved run %s could not be dropped: %s", path.stem[:8], exc)
    return n


Runner = Callable[["Job", "RunControl"], Dict[str, List[str]]]


class RunControl:
    """What a run may do with its own job: say how far it got, and learn it was cancelled."""

    def __init__(self, queue: "Queue", job: Job):
        self._queue, self._job = queue, job
        self.cancel = threading.Event()
        self.soft = threading.Event()        # Stop, softly: a run that can (a streamed one) ends now and keeps what is finished
        self._versions = 0                   # how many times the growing result was announced: rises over a second attempt too
        self.soft_ok = False                 # set by a run that understands `soft`; for any other run a soft stop is a hard one

    def check_cancel(self) -> None:
        if self.cancel.is_set():
            raise Cancelled()

    def _say_progress(self, done: int, total: int, stage: str) -> None:
        """One log line per step (a long run: per twentieth), so the backend's own log shows where a run is."""
        if total <= 0 or not 0 <= done <= total:
            return
        every = 1 if total <= 40 else max(1, total // 20)
        if done % every and done != total:
            return
        now = time.time()
        at = getattr(self, "_stage_at", None)            # (stage, step and time it started at, step and time of the last line)
        timing = ""
        if at is None or at[0] != stage or done <= at[3]:
            self._stage_at = (stage, done, now, done, now)
        else:
            _stage, first, began, last, then = at
            elapsed = now - began
            left = f", about {max(0, (total - done) * elapsed / (done - first)):.0f}s left" if done < total and elapsed > 2 else ""
            timing = f", {(now - then) / (done - last):.1f}s per step, {elapsed:.0f}s in this stage{left}"
            self._stage_at = (stage, first, began, done, now)
        log.info("job %s: %s %d of %d (%d%%)%s", self._job.id[:8], stage, done, total, 100 * done // total, timing)

    def mark(self, stage: str) -> None:
        """`stage` begins now: its first step is timed from here."""
        now = time.time()
        self._stage_at = (stage, 0, now, 0, now)

    def briefing(self, question) -> None:
        """Show the person a question the run waits on ({id, question}), or None once it is answered or gone."""
        self._job.briefing = question
        self._queue._emit({"type": "briefing", "job": self._job.id})

    def partial(self, kind: str, sha: str, frames: int, total: int, part: bool = False) -> Optional[str]:
        """The run has more of its result than before: `sha` is the longer file (`frames` of `total`). Returns the sha it replaced, so the
        run (which knows whether anything else holds it) can drop that file. With `part`, `sha` is one more piece of the whole instead
        (`parts` lists them in order; the app joins them) and nothing is replaced."""
        held = self._job.partial or {}
        before = held.get("sha")
        self._versions = n = self._versions + 1
        if part:
            self._job.partial = {"kind": kind, "parts": [*(held.get("parts") or []), sha], "frames": int(frames), "total": int(total), "n": n}
            self._queue._emit({"type": "partial", "job": self._job.id, **self._job.partial})
            return None
        self._job.partial = {"kind": kind, "sha": sha, "frames": int(frames), "total": int(total), "n": n}
        self._queue._emit({"type": "partial", "job": self._job.id, **self._job.partial})
        return before if before != sha else None

    def begin_again(self) -> List[str]:
        """The run starts over: what it had announced so far is not part of the new attempt. -> the shas nobody needs now."""
        held, self._job.partial = self._job.partial or {}, None
        return [sha for sha in (held.get("sha"), *(held.get("parts") or [])) if sha]

    def progress(self, done: int, total: int, stage: str = "sample") -> None:
        self._job.progress = {"done": int(done), "total": int(total), "stage": stage}
        self._say_progress(int(done), int(total), stage)
        self._queue._emit({"type": "progress", "job": self._job.id, **self._job.progress})


class Queue:
    def __init__(self, state: Path, runner: Runner, backend_version: str,
                 ready: Optional[Callable[[Job], bool]] = None, code: str = "", holds: Optional[Callable[[str], bool]] = None):
        self.dir = Path(state) / "jobs"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.order_file = Path(state) / "queue.json"
        self.runner = runner
        self.ready = ready or (lambda job: True)       # a job waits, without holding up the others, until it is ready
        self.holds = holds or (lambda sha: True)       # whether the file of a result is still in the store
        self.save_error = ""
        self.backend_version = backend_version
        self.code = code                               # the commit this server runs
        self.jobs: Dict[str, Job] = {}
        self.order: List[str] = []
        self.listeners: List[Callable[[dict], None]] = []
        self._lock = threading.RLock()
        self._wake = threading.Condition(self._lock)
        self._running: Optional[RunControl] = None
        self._cancel_at: Optional[float] = None
        self._stop = False
        self.paused = ""                       # a reason while new jobs are refused (a restart is under way)
        self._thread: Optional[threading.Thread] = None
        self._load()

    # --- storage --------------------------------------------------------------------------------

    def _load(self) -> None:
        for path in sorted(self.dir.glob("*.json")):
            try:
                job = Job.from_dict(json.loads(path.read_text(encoding="utf-8")))
            except (OSError, ValueError, TypeError):
                aside = path.with_name(path.name + f".unreadable-{int(time.time())}")
                os.replace(path, aside)          # kept for a look, never silently dropped
                log.warning("The saved run %s could not be read, so it is not run. It is kept as %s.", path.stem[:8], aside.name)
                continue
            if job.state == "running":
                job.state, job.finished = "failed", time.time()
                job.partial = None
                job.error = {"stage": "", "module": "", "reason": "The server stopped while this job was running" + (f": {why}." if (why := os.environ.get("FUNUI_LAST_EXIT", "")) else ".")}
                self._save(job)
            elif job.state == "queued":
                why = self._refusal(job.manifest)
                try:
                    if not why and manifest_mod.job_id(job.manifest) != job.id:
                        why = "This job's plan was changed after it was made, so it is not run."
                except manifest_mod.ManifestError as exc:
                    why = str(exc)
                if why:
                    job.state, job.finished = "failed", time.time()
                    job.error = {"stage": "", "module": "", "reason": why}
                    self._save(job)
            self.jobs[job.id] = job
        try:
            order = json.loads(self.order_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            order = []
        queued = [j for j in self.jobs.values() if j.state == "queued"]
        listed = [i for i in order if isinstance(i, str) and i in self.jobs and self.jobs[i].state == "queued"]
        rest = sorted((j for j in queued if j.id not in listed), key=lambda j: j.created)
        self.order = listed + [j.id for j in rest]
        self._save_order()

    def _write(self, path: Path, data) -> None:
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(data), encoding="utf-8")
        os.replace(tmp, path)

    def _save(self, job: Job) -> None:
        try:
            self._write(self.dir / f"{job.id}.json", job.to_public(with_manifest=True))
        except OSError as exc:                     # a full disk must not stop the queue; the state stays in memory
            self.save_error = f"Could not save job {job.id[:12]}: {exc}"

    def _save_order(self) -> None:
        try:
            self._write(self.order_file, self.order)
        except OSError as exc:
            self.save_error = f"Could not save the queue order: {exc}"

    def _emit(self, event: dict) -> None:
        for listener in list(self.listeners):
            try:
                listener(event)
            except Exception:
                pass

    def _changed(self, job: Job) -> None:
        self._save(job)
        self._emit({"type": "job", "job": job.to_public()})

    # --- the API side ---------------------------------------------------------------------------

    def _refusal(self, manifest) -> str:
        """Why a waiting job may not run on this server, or "" (checked on arrival and again after a restart)."""
        problems = manifest_mod.check(manifest)
        if problems:
            return "This job's request is damaged: " + "; ".join(problems)
        if manifest.get("backend_version") != self.backend_version:
            return (f"This job was planned for backend {manifest.get('backend_version')!r}, and this server is "
                    f"{self.backend_version!r}. Plan it again so it matches what this server runs.")
        try:
            if manifest_mod.job_id(manifest) is None:
                return "This job has no id."
        except manifest_mod.ManifestError as exc:
            return str(exc)
        return ""

    def submit(self, manifest: Dict[str, Any]) -> Job:
        """Queue a manifest. Refuses one whose shape is wrong or that was made for another backend. The same request still running, or finished and
        whole, is its own answer; one that is being stopped is waited for first, and then made anew. Blocks for that long."""
        job_id, _frozen = manifest_mod.freeze(manifest)          # raises ManifestError with every problem
        if manifest.get("backend_version") != self.backend_version:
            raise manifest_mod.ManifestError(
                f"This job was planned for backend {manifest.get('backend_version')!r}, and this server is "
                f"{self.backend_version!r}. Plan it again so it matches what this server runs.")
        with self._lock:
            end = time.monotonic() + self.CANCEL_GRACE
            while self._stopping(job_id) and time.monotonic() < end:
                self._wake.wait(1.0)
            if self.paused:
                raise Paused(self.paused)
            if self._stopping(job_id):
                raise Paused("The same run is still being stopped. Try again in a moment.")
            job = self.jobs.get(job_id)
            if job is not None and (job.state in ("queued", "running") or job.state == "done" and not job.cut and job.code == self.code and self._still_there(job)):
                return job
            job = Job(id=job_id, manifest=manifest_mod.thaw(_frozen))
            self.jobs[job_id] = job
            self.order.append(job_id)
            self._changed(job)
            self._save_order()
            self._prune()
            self._wake.notify_all()
            return job

    def _stopping(self, job_id: str) -> bool:
        run = self._running
        return run is not None and run._job.id == job_id and (run.cancel.is_set() or run.soft.is_set())

    def _still_there(self, job: Job) -> bool:
        """Whether a finished job's files are all in the store: the person may have cleaned it, and then the job runs again."""
        return all(self.holds(sha) for shas in (job.results or {}).values() for sha in (shas if isinstance(shas, list) else []) if isinstance(sha, str))

    def get(self, job_id: str) -> Optional[Job]:
        with self._lock:
            return self.jobs.get(job_id)

    def listing(self) -> dict:
        with self._lock:
            running = [j.to_public() for j in self.jobs.values() if j.state == "running"]
            queued = [self.jobs[i].to_public() for i in self.order]
            recent = sorted((j for j in self.jobs.values() if j.state in FINAL), key=lambda j: -(j.finished or 0))
            return {"running": running, "queued": queued, "recent": [j.to_public() for j in recent[:50]]}

    def cancel(self, job_id: str, soft: bool = False) -> Job:
        with self._lock:
            job = self.jobs.get(job_id)
            if job is None:
                raise KeyError(job_id)
            if job.state == "queued":
                self.order.remove(job_id)
                job.state, job.finished = "cancelled", time.time()
                self._changed(job)
                self._save_order()
            elif job.state == "running" and self._running is not None:
                if soft and self._running.soft_ok:
                    self._running.soft.set()         # the run ends at its next step with what it has finished
                    return job
                self._running.cancel.set()           # the run stops at its next step; the worker marks it
                self._cancel_at = self._cancel_at or time.monotonic()
            return job

    def reorder(self, ids: List[str]) -> List[str]:
        """Set the waiting order. Must name exactly the jobs that are waiting now, each once."""
        with self._lock:
            if (not isinstance(ids, list) or not all(isinstance(i, str) for i in ids)
                    or sorted(ids) != sorted(self.order) or len(set(ids)) != len(ids)):
                raise ValueError("The new order must list every waiting job exactly once.")
            self.order = list(ids)
            self._save_order()
            self._emit({"type": "queue", "order": list(self.order)})
            return list(self.order)

    def busy(self) -> bool:
        """True while anything runs or waits. A restart or update must not happen then."""
        with self._lock:
            return bool(self.order) or self._running is not None

    def counts(self) -> Dict[str, int]:
        with self._lock:
            return {"running": int(self._running is not None), "waiting": len(self.order)}

    def drop_all(self, wait: float = 30.0) -> bool:
        """Cancel every waiting and running job. True once nothing runs; False if a run would not stop in time."""
        with self._lock:
            for job_id in list(self.order):
                self.cancel(job_id)
            if self._running is not None:
                self._running.cancel.set()
        end = time.monotonic() + wait
        while time.monotonic() < end:
            with self._lock:
                if self._running is None:
                    return True
            time.sleep(0.05)
        return False

    def _drop_captures(self) -> None:
        """What older jobs captured was taken by the app when they ended: it goes from memory and from their files."""
        holding = sorted((j for j in self.jobs.values() if j.state in FINAL and j.captures), key=lambda j: j.finished or 0)
        for job in holding[:-KEEP_CAPTURES]:
            job.captures = {}
            self._save(job)

    def _prune(self) -> None:
        done = sorted((j for j in self.jobs.values() if j.state in FINAL), key=lambda j: j.finished or 0)
        for job in done[:-KEEP_FINISHED] if len(done) > KEEP_FINISHED else []:
            self.jobs.pop(job.id, None)
            try:
                (self.dir / f"{job.id}.json").unlink()
            except OSError:
                pass

    # --- the worker -----------------------------------------------------------------------------

    def start(self) -> None:
        self._thread = threading.Thread(target=self._work, name="funui-jobs", daemon=True)
        self._thread.start()
        threading.Thread(target=self._watch, name="funui-jobs-watch", daemon=True).start()

    WATCH_EVERY = 5.0
    STUCK_AFTER = 180.0                    # seconds a run may show no step before the log says where it is
    CANCEL_GRACE = 60.0                    # seconds a Stop may take before the server restarts to end a run that ignores it
    on_stuck = None                        # set by the app: ends a run that ignores Stop (the process restarts)

    def _watch(self) -> None:
        """A run that hangs cannot be killed from here, only seen: the log gets where its thread is, and a Stop that
        is ignored for CANCEL_GRACE seconds restarts the server (which is what ends a hung run)."""
        told = None
        while not self._stop:
            time.sleep(self.WATCH_EVERY)
            with self._lock:
                control, job = self._running, (self._running._job if self._running is not None else None)
                if control is None:
                    self._cancel_at, told = None, None
                    continue
                age = time.time() - (job.started or time.time())
                silent = not job.progress
                asked = self._cancel_at
            if asked and time.monotonic() - asked > self.CANCEL_GRACE and self.on_stuck is not None:
                log.warning("job %s ignored Stop for %.0fs (a hung run): the server restarts to end it.", job.id[:8], self.CANCEL_GRACE)
                self._cancel_at = None
                self._save(replace(job, state="cancelled", finished=time.time(), partial=None))          # what the restarted server reads: it was stopped, it did not fail
                self.on_stuck()
                return
            if silent and age > self.STUCK_AFTER and told != job.id:
                told = job.id
                frame = sys._current_frames().get(self._thread.ident) if self._thread is not None else None
                where = "".join(traceback.format_stack(frame, limit=12)) if frame is not None else "(no stack)"
                log.warning("job %s has shown no step for %.0fs. Where its thread is:\n%s", job.id[:8], age, where)

    def stop(self, timeout: float = 10.0) -> None:
        with self._lock:
            self._stop = True
            if self._running is not None:
                self._running.cancel.set()
            self._wake.notify_all()
        if self._thread is not None:
            self._thread.join(timeout)

    def poke(self) -> None:
        """Something a waiting job needs may have arrived (an upload finished)."""
        with self._lock:
            self._wake.notify_all()

    def _first_ready(self) -> Optional[str]:
        for job_id in list(self.order):
            job = self.jobs[job_id]
            try:
                if self.ready(job):
                    return job_id
            except Exception as exc:              # a job that cannot even be checked fails; the others go on
                self.order.remove(job_id)
                job.state, job.finished = "failed", time.time()
                job.error = {"stage": "", "module": "", "reason": f"This job could not be checked: {type(exc).__name__}: {exc}"}
                self._save_order()
                self._changed(job)
        return None

    def _next(self) -> Optional[Job]:
        with self._lock:
            pick = None
            while not self._stop:
                pick = self._first_ready()
                if pick is not None:
                    break
                self._wake.wait(1.0)
            if self._stop:
                return None
            self.order.remove(pick)
            job = self.jobs[pick]
            self._save_order()
            job.state, job.started, job.progress, job.code = "running", time.time(), {}, self.code
            log.info("job %s started: %s", job.id[:8], _describe(job.manifest) if log_policy.xverbose else (job.manifest.get("model") or {}).get("family", "generation"))
            self._running = RunControl(self, job)
            self._changed(job)
            return job

    def _work(self) -> None:
        while True:
            try:
                self._work_one()
            except _Stop:
                return
            except Exception:                     # the worker never dies: anything unexpected is logged and it goes on
                self.save_error = traceback.format_exc(limit=5)
                with self._lock:
                    if self._running is not None:
                        job = self._running._job
                        job.state, job.finished = "failed", time.time()
                        job.error = {"stage": "", "module": "", "reason": "The server hit an internal error around this job."}
                        self._running = None
                        self._changed(job)
                time.sleep(0.5)

    def _work_one(self) -> None:
        for _once in (1,):
            job = self._next()
            if job is None:
                raise _Stop()
            control = self._running
            try:
                results = self.runner(job, control)
                state, error = "done", None
            except Cancelled:
                results, state, error = {}, "cancelled", None
            except JobFailed as exc:
                results, state = exc.results, "failed"
                error = {"stage": exc.stage, "module": exc.module, "reason": exc.reason, **({"refused": True} if exc.refused else {})}
            except Exception as exc:               # a bug or an unexpected failure: the job fails, the server lives
                results, state = {}, "failed"
                error = {"stage": "", "module": "", "reason": f"{type(exc).__name__}: {exc}",
                         "trace": traceback.format_exc(limit=8)}
            with self._lock:
                job.results = results or {}
                job.partial = None                  # the finished result (if any) is the whole of it now
                job.state, job.error, job.finished = state, error, time.time()
                job.cut = state == "done" and control.soft.is_set()
                self._running = None
                self._cancel_at = None                  # that Stop was answered: it must not count against the next run
                self._wake.notify_all()                 # the same request may be waiting to be made again
                self._changed(job)
                self._drop_captures()
            took = job.finished - (job.started or job.finished)
            if state == "done":
                log.info("job %s done in %.0fs: %s", job.id[:8], took, ", ".join(f"{k} x{len(v)}" for k, v in (job.results or {}).items()) or "no results")
            elif state == "cancelled":
                log.info("job %s cancelled after %.0fs", job.id[:8], took)
            else:
                log.warning("job %s failed after %.0fs%s: %s", job.id[:8], took, f" at {error['stage']}" if error and error.get("stage") else "", (error or {}).get("reason", ""))
