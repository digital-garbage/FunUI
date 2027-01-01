"""Runs as the app sees them: sent to the backend, followed, and their results kept on this computer.

The backend's queue is the one record of what runs; this keeps only what the
app needs beside it: which page and scenes a run belongs to (so a reload finds
it again) and where its finished files are cached here. Results are downloaded
once and then served from this computer, so viewing never waits on the network.
"""

from core import log_policy

import errno
import itertools
import os
import socket
import threading
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional

from shared.manifest import job_id

from .connection import CorruptDownload, ServerError

EXT = {"picture": ".png", "video": ".mp4", "audio": ".wav"}
LIVE = ("queued", "running")
POLL = 1.0
NOWHERE = object()          # `lost_on` of a run no backend was asked about
BIG_LEARNED = 1 << 20          # bytes: what a module drew from the ratings beyond this travels as a file the backend keeps


class Runs:
    def __init__(self, cache: Path, session_of: Callable[[], Optional[object]], on_event: Callable[[dict], None],
                 on_here: Callable[..., None] = lambda *shas: None):
        """`on_here(*shas)`: told which results are on this computer now, whole."""
        self.on_here = on_here
        self.cache = Path(cache).expanduser()
        self.cache.mkdir(parents=True, exist_ok=True)
        self.session_of, self.on_event = session_of, on_event
        self.lock = threading.Lock()
        self.jobs: Dict[str, dict] = {}            # id -> {"extra": ..., "client": ..., "seen": public job, "outputs": ...}
        self.sending = 0                           # runs whose pictures are on their way to the backend, not queued there yet
        self.fetching: set = set()                 # runs whose result a thread is bringing right now
        self.parts_lock = threading.Lock()         # a streamed video's pieces are fetched, joined and removed by one thread at a time
        self.stop = threading.Event()
        threading.Thread(target=self._follow, daemon=True, name="funui-runs").start()

    # --- asked by the app -------------------------------------------------------------------

    def submit(self, manifest: dict, client_id: str = "", extra: Optional[dict] = None) -> str:
        with self.lock:
            self.sending += 1
        try:
            return self._submit(manifest, client_id, extra)
        finally:
            with self.lock:
                self.sending -= 1

    def _submit(self, manifest: dict, client_id: str, extra: Optional[dict]) -> str:
        session = self.session_of()
        if session is None:
            raise RuntimeError("No backend is connected.")
        from . import learning
        from core import log
        extra = dict(extra or {})
        recipe = self._recipe(session, manifest, extra)
        log.new_run()                                  # a warning said once is said again for each new generation
        began = time.perf_counter()
        manifest, pending, notes = learning.prepare(manifest, self.titles())
        _log_notes(notes)
        prepared = time.perf_counter()
        self._send_media(session.conn, manifest)
        self._send_learned(session.conn, manifest)
        sent = time.perf_counter()
        try:
            job = session.conn.submit(manifest)["job"]
        except ServerError as exc:
            if exc.status or not exc.lost:
                raise
            # A backend too busy to answer may still have taken the run: it is followed under the name the backend gives it, not left unseen.
            job = {"id": job_id(manifest), "state": "queued", "progress": {}, "results": {}, "error": None, "notes": []}
            log.warning("Run", f"Job {job['id'][:8]}: the backend did not say whether it took the run. It is followed, and marked failed if the backend does not have it.")
        _log_notes([f"Run: handed to the backend in {time.perf_counter() - began:.1f} s ({prepared - began:.1f} s preparing on this computer, "
                    f"{sent - prepared:.1f} s sending pictures and clips, {time.perf_counter() - sent:.1f} s for the backend to accept)"])
        with self.lock:
            self.jobs[job["id"]] = {"client": client_id, "extra": extra, "seen": job, "outputs": None,
                                    "learning": pending, "recipe": recipe}
        if not log_policy.xverbose:
            log.info("Run", f"Job {job['id'][:8]} submitted")
        self._say(job["id"])
        return job["id"]

    @staticmethod
    def _recipe(session, manifest: dict, extra: dict) -> Optional[dict]:
        """How this run makes its video, to go into the finished file; None when the project keeps that out of its videos."""
        from . import recipe
        made = extra.get("funui_made") if isinstance(extra.get("funui_made"), dict) else {}
        extra["funui_made"] = {k: v for k, v in made.items() if k not in ("typed", "recipe")}          # only for the file: every note about the run would carry it along
        if not made:
            extra.pop("funui_made")
        if made.get("recipe") is False or made.get("preview"):
            return None
        try:
            return recipe.of(manifest, session.conn.capabilities() or {}, made)
        except Exception as exc:  # noqa: BLE001 -- the video matters more than the note in it
            _log_notes([f"The settings of this run will not be in its video: {exc}"])
            return None

    def _sign(self, job_id: str, path: Path) -> None:
        """Put the run's settings into its finished file (client/recipe.py). A file that cannot take them stays as it is."""
        from . import recipe
        with self.lock:
            own = self.jobs[job_id].get("recipe")
        if own:
            try:
                recipe.write(path, own)
            except OSError:
                pass

    @staticmethod
    def _send_learned(conn, manifest: dict) -> None:
        """What a module drew from the ratings, when it is big (EchoShift's clips), goes to the backend once as a file named by its content.
        A run whose clips did not change since the last one sends only the name."""
        import hashlib
        import json
        import tempfile
        from pathlib import Path
        for got in (manifest.get("learned") or {}).values():
            for key, value in list(got.items()):
                if not isinstance(value, (dict, list)):
                    continue
                data = json.dumps(value, separators=(",", ":"), sort_keys=True).encode("utf-8")
                if len(data) < BIG_LEARNED:
                    continue
                sha = hashlib.sha256(data).hexdigest()
                if not conn.has(sha)[0]:
                    with tempfile.TemporaryDirectory() as folder:
                        path = Path(folder) / "learned"
                        path.write_bytes(data)
                        conn.upload(path, sha)
                got[key] = {"asset": sha}

    @staticmethod
    def _send_media(conn, manifest: dict) -> None:
        """The pictures this run carries go to the backend first, unless it has them already."""
        from pathlib import Path
        from . import stations
        for items in ((manifest.get("inputs") or {}).get("media") or {}).values():
            for item in items:
                sha = item["sha256"]
                have, _size = conn.has(sha)
                path = stations.MEDIA_FILES.get(sha)
                if not have:
                    if not path or not Path(path).is_file():
                        raise ValueError("A picture of this run is no longer on this computer.")
                    conn.upload(Path(path), sha)

    def titles(self) -> Dict[str, str]:
        """Module titles as the connected backend declares them, for the Log."""
        session = self.session_of()
        try:
            caps = session.conn.capabilities() if session is not None and session.conn is not None else {}
        except Exception:  # noqa: BLE001
            caps = {}
        from . import catalog
        return {m: (d or {}).get("title", m) for m, d in {**catalog.module_decls(), **((caps or {}).get("module_decls") or {})}.items()}

    def cancel(self, job_id: str, hard: bool = False) -> bool:
        """Stop a run. A streamed run is stopped softly unless `hard`: it ends now and keeps what is finished."""
        session = self.session_of()
        if session is None:
            return self._stop_unheard(job_id, hard)
        try:
            job = session.conn.cancel(job_id, soft=not hard)
        except ServerError:
            return False
        self._update(job_id, job)
        return job.get("state") == "cancelled"

    def _stop_unheard(self, job_id: str, hard: bool) -> bool:
        """Stop with no backend to tell: the run ends here and says so, and the stop is passed on when that backend is back."""
        with self.lock:
            entry = self.jobs.get(job_id)
            if entry is None or entry["seen"].get("state") not in LIVE:
                return False
            entry["lost_on"], entry["stop_later"] = NOWHERE, hard
            seen = dict(entry["seen"])
        self._update(job_id, {**seen, "state": "failed", "error": {"message": "No backend is connected, so this run could not be stopped there yet. "
                                                                              "If it is still going when that backend is connected again, it is stopped then."}})
        return True

    def working(self) -> bool:
        """A run is on its way to the backend or on it, or a finished one's result is still on its way back: the backend is busy then, and slow to answer checks."""
        with self.lock:
            return self.sending > 0 or any(j["seen"].get("state") in LIVE or (_brings(j["seen"]) and j["outputs"] is None) for j in self.jobs.values())

    def queue(self) -> dict:
        """What is still going, oldest first, with what each belongs to."""
        with self.lock:
            items = [(jid, j) for jid, j in self.jobs.items() if j["seen"].get("state") in LIVE]
        return {"running": [self._public(jid) for jid, j in items if j["seen"]["state"] == "running"],
                "pending": [self._public(jid) for jid, j in items if j["seen"]["state"] == "queued"]}

    def get(self, job_id: str) -> Optional[dict]:
        with self.lock:
            if job_id not in self.jobs:
                return None
        return self._public(job_id)

    @staticmethod
    def _over(j: dict) -> bool:
        """The run has ended and all it brings is here."""
        return j["seen"].get("state") not in LIVE and not (_brings(j["seen"]) and j["outputs"] is None)

    def told(self, job_id: str) -> None:
        """Its page has the end of this run, so no other page needs to put the result on its clip."""
        with self.lock:
            j = self.jobs.get(job_id)
            if j is not None and self._over(j):
                j["told"] = True

    def left(self, client: str, here) -> Optional[dict]:
        """The oldest run nobody looks after, this client's own before those of others: its page is not among those open now (`here`), and no
        page said it has the end of the run. It belongs to `client` from here on, which puts the result on its clip. None when there is none."""
        with self.lock:
            for jid, j in sorted(self.jobs.items(), key=lambda one: one[1]["client"] != client):
                extra, own = j["extra"], j["client"] == client
                if j.get("told") or j["seen"].get("state") == "cancelled" or not extra.get("funui_project_id"):
                    continue
                if not own and (j["client"] in here or (extra.get("funui_made") or {}).get("preview")):       # a training preview goes on no clip
                    continue
                j["client"] = client
                break
            else:
                return None
        return self._public(jid)

    def file(self, name: str) -> Optional[Path]:
        if "/" in name or "\\" in name or name.startswith("."):
            return None
        path = self.cache / name
        return path if path.is_file() else None

    # --- following ----------------------------------------------------------------------------

    def _public(self, job_id: str) -> dict:
        with self.lock:
            j = self.jobs[job_id]
            seen = dict(j["seen"])
            error = seen.get("error")
            if isinstance(error, dict) and "message" not in error:       # the backend says `reason`; the app reads `message`
                error = dict(error, message=error.get("reason") or "the run failed")
            state = "done" if _brings(seen) and j["outputs"] is None else seen.get("state")          # a failed run's finished part is still on its way: the page shows the transfer
            return {"id": job_id, "state": state, "started": seen.get("started"), "progress": seen.get("progress") or {},
                    "error": error, "client": j["client"], "extra": dict(j["extra"]),
                    "outputs": j["outputs"], "notes": list(seen.get("notes") or []),
                    "briefing": seen.get("briefing"), "live": j.get("live")}

    def _say(self, job_id: str) -> None:
        try:
            self.on_event({"type": "run", "data": self._public(job_id)})
        except Exception:  # noqa: BLE001  a closed page must not stop the follower
            pass

    def _update(self, job_id: str, job: dict) -> None:
        with self.lock:
            entry = self.jobs.get(job_id)
            if entry is None:
                return
            before = (entry["seen"].get("state"), entry["seen"].get("progress"), entry["seen"].get("briefing"))
            if before[0] == "done" and job.get("state") in LIVE:
                return                                       # an answer asked before the end, arriving after it (Stop's, on its own thread)
            if job.get("state") == "failed" and not job.get("results"):
                # The backend went away in the middle of a streamed video: the parts that are here already are the result.
                here = list(itertools.takewhile(lambda sha: self._piece(job_id, sha).is_file(), (entry["seen"].get("partial") or {}).get("parts") or []))
                if here:
                    job, entry["cut_off"] = {**job, "results": {"video_parts": here}}, True
            elif _brings(job) and entry.pop("cut_off", False):
                entry["outputs"] = None                      # another backend has all of it after all
            entry["seen"] = job
            changed = before != (job.get("state"), job.get("progress"), job.get("briefing"))
            ended = changed and before[0] in LIVE and job.get("state") not in LIVE
            if before[0] == "failed" and job.get("state") != "failed":
                entry["told"] = False                        # its page heard of a failure, and it goes on or finished after all
        if ended:
            if not log_policy.xverbose:
                from core import log
                start, end = job.get("started"), job.get("finished")
                elapsed = f" in {end-start:.1f}s" if start and end else ""
                reason = (job.get("error") or {}).get("reason") or (job.get("error") or {}).get("message")
                report = log.warning if job.get("state") == "failed" else log.info
                report("Run", f"Job {job_id[:8]} {job.get('state')}{elapsed}" + (f" - {reason}" if reason else ""))
            _log_notes(job.get("notes") or [])
            if job.get("state") == "failed":
                try:
                    from . import stations
                    if stations.hold_failed(job.get("error")):
                        job["error"] = dict(job["error"], held=True)        # said with the failure: the next run goes without this module
                except Exception:  # noqa: BLE001 -- keeping a note of the fault must not stop the follower
                    pass
        if job.get("state") in LIVE and job.get("partial"):
            self._fetch_live_later(job_id, job["partial"])         # in the background: the progress shown never waits for a download
        if job.get("state") not in LIVE and self.jobs[job_id].get("live") and not _brings(job):
            self._drop_live(job_id)
            changed = True
        with self.lock:                                      # Stop's thread and the follower can both hear of the end
            fetch = _brings(job) and self.jobs[job_id]["outputs"] is None and job_id not in self.fetching
            if fetch:
                self.fetching.add(job_id)
        if fetch:
            try:
                self._fetch(job_id, job)
            finally:
                with self.lock:
                    self.fetching.discard(job_id)
            changed = True
            if self.jobs[job_id].get("live"):            # the preview stays playable until the finished video is here
                self._drop_live(job_id, keep_parts=True)
            try:
                from . import learning
                if job.get("state") == "done":
                    learning.finish(job_id, self.jobs[job_id].pop("learning", None), job)
            except Exception as exc:  # noqa: BLE001  a rating record must never fail a finished run
                import logging
                logging.getLogger(__name__).warning("could not keep run %s for ratings: %s", job_id, exc)
        if job.get("state") not in LIVE:
            job.pop("captures", None)                     # taken above: megabytes that nothing reads again
        if changed:
            self._say(job_id)

    def _fetch_live_later(self, job_id: str, partial: dict) -> None:
        """One live download at a time per run, on its own thread; a newer version asked for meanwhile is fetched next."""
        with self.lock:
            entry = self.jobs.get(job_id)
            if entry is None:
                return
            entry["live_want"] = partial
            if entry.get("live_thread") is not None and entry["live_thread"].is_alive():
                return

            def run():
                while True:
                    with self.lock:
                        e = self.jobs.get(job_id)
                        want = e.pop("live_want", None) if e else None
                    if want is None:
                        return
                    try:
                        if self._fetch_live(job_id, want):
                            self._say(job_id)
                    except Exception:  # noqa: BLE001 -- a preview that fails is tried again on the next beat
                        import logging
                        logging.getLogger(__name__).exception("Run %s: the live preview could not be fetched", job_id)
            entry["live_thread"] = threading.Thread(target=run, daemon=True, name="funui-live")
            entry["live_thread"].start()

    def _wait_live(self, job_id: str) -> None:
        """The finished video reuses the parts the preview brought: a preview download still going is let finish first."""
        with self.lock:
            entry = self.jobs.get(job_id) or {}
            entry.pop("live_want", None)
            thread = entry.get("live_thread")
        if thread is not None and thread is not threading.current_thread():
            thread.join(600)

    def _fetch_live(self, job_id: str, partial: dict) -> bool:
        """The longer version of a video the run is still making, copied over the shorter one on this computer.
        Returns whether the app has something new to show."""
        with self.lock:
            entry = self.jobs.get(job_id)
            if entry is None or (entry.get("live") or {}).get("n") == partial.get("n") or entry.get("live_rest", 0) > time.monotonic():
                return False
        session = self.session_of()
        if session is None:
            return False
        name = f"{job_id}-live-{partial.get('n')}{EXT.get(partial.get('kind'), '')}"       # a file that has been shown is never written over: a player still reading it would get the new bytes at the old offsets
        path = self.cache / name
        tmp = path.with_suffix(path.suffix + ".part")
        try:
            if partial.get("parts"):
                self._join_parts(session, job_id, partial["parts"], path, tmp)
            else:
                session.conn.download(partial["sha"], tmp)
                tmp.replace(path)                   # a player reading the old file keeps it until it reloads; the name stays the same
        except (OSError, RuntimeError, ServerError, ValueError) as exc:
            tmp.unlink(missing_ok=True)
            if getattr(exc, "errno", None) in (errno.ENOSPC, errno.EDQUOT):          # no room: joining it again every second would only wear the disk
                with self.lock:
                    first, entry["live_rest"] = "live_rest" not in entry, time.monotonic() + self.FULL_WAIT
                if first:
                    from core import log
                    log.warning("Run", f"Job {job_id[:8]}: the live preview waits, the disk of this computer is full. Free some room.")
            return False                            # tried again on the next beat, if the run has not moved on
        with self.lock:
            older = (self.jobs.get(job_id, {}).get("live") or {}).get("filename")
            if job_id in self.jobs:
                self.jobs[job_id]["live"] = {"filename": name, "subfolder": "", "type": "temp", "kind": partial.get("kind"),
                                             "frames": partial.get("frames"), "total": partial.get("total"), "n": partial.get("n")}
        for stale in self.cache.glob(f"{job_id}-live-*"):               # the version before this one may still be playing: it stays until the next one is in
            if stale.name not in (name, older):
                stale.unlink(missing_ok=True)
        return True

    def _piece(self, job_id: str, sha: str) -> Path:
        """Where a part of a streamed video is kept, named by what is in it: a part of an earlier run is never taken for this one's."""
        return self.cache / f"{job_id}-part-{sha[:20]}.mov"

    def _join_parts(self, session, job_id: str, shas: list, path: Path, tmp: Path, whole: bool = False) -> None:
        """The growing video is joined here, on this computer: each part the backend made is fetched once, and all of them are put end to end
        as they are (no re-encoding)."""
        with self.parts_lock:
            self._join_locked(session, job_id, shas, path, tmp, whole)

    def _join_locked(self, session, job_id: str, shas: list, path: Path, tmp: Path, whole: bool) -> None:
        from core import video_pipe
        have = []
        for k, sha in enumerate(shas):
            piece = self._piece(job_id, sha)
            if not piece.is_file():
                got = piece.with_suffix(".mov.part")
                session.conn.download(sha, got)
                got.replace(piece)
                self._count_transfer(job_id, session)
            have.append(piece)
        for stale in self.cache.glob(f"{job_id}-part-*.mov"):
            if stale not in have:
                stale.unlink(missing_ok=True)
        try:
            video_pipe.join_files(have, tmp, self.cache)
        except video_pipe.ClipError as exc:
            for code in (errno.ENOSPC, errno.EDQUOT):           # ffmpeg has only words for it
                if os.strerror(code) in str(exc):
                    raise OSError(code, os.strerror(code)) from None
            raise ValueError(str(exc)) from None
        if whole:
            self._sign(job_id, tmp)
        tmp.replace(path)

    def _count_transfer(self, job_id: str, session) -> None:
        """Adds one part's download to the run's total, for the Transfer line once the video is whole."""
        took = getattr(session.conn, "last_download", None)
        if not took:
            return
        with self.lock:
            entry = self.jobs.get(job_id)
            if entry is None:
                return
            t = entry.setdefault("transfer", {"bytes": 0, "seconds": 0.0, "parts": 0, "wait": 0.0, "routes": set()})
            t["bytes"] += took.get("bytes", 0)
            t["seconds"] += took.get("seconds", 0.0)
            t["parts"] += 1
            t["wait"] += took.get("wait_avg", 0.0)
            t["routes"].update(took.get("routes", []))

    def _say_transfer(self, job_id: str) -> None:
        with self.lock:
            t = (self.jobs.get(job_id) or {}).pop("transfer", None)
        if not t or t["seconds"] <= 0:
            return
        session = self.session_of()
        mb = t["bytes"] / 1e6
        routes = sorted(t["routes"])
        how = " and ".join(("the direct port " + r) if ":" in r else r for r in routes) or "the main connection"
        why = "" if any(":" in r for r in routes) or not getattr(session, "direct_why", "") else f" (not the direct port: {session.direct_why})"
        _log_notes([f"Transfer: the streamed video came to this computer in {t['parts']} parts as they were made: {mb:.1f} MB in "
                    f"{t['seconds']:.1f} s of downloading ({mb / t['seconds']:.1f} MB/s), the backend took {t['wait'] / t['parts']:.1f} s on "
                    f"average to start each part; over {how}{why}"])

    def _drop_live(self, job_id: str, keep_parts: bool = False) -> None:
        with self.lock:
            entry = self.jobs.get(job_id)
            live = entry.pop("live", None) if entry else None
        for piece in ([] if keep_parts else self.cache.glob(f"{job_id}-part*.mov*")):          # a finished run's parts are joined into its result next
            piece.unlink(missing_ok=True)
        for old in self.cache.glob(f"{job_id}-live-*"):
            old.unlink(missing_ok=True)

    def _fetch(self, job_id: str, job: dict) -> None:
        session = self.session_of()
        outputs = {"images": [], "video": [], "audio": []}
        failed, full = None, False
        for kind, shas in (job.get("results") or {}).items():
            if kind == "clean":                        # not a result of its own: see _keep_clean
                continue
            if kind == "video_parts":                  # a streamed video: the parts it was made in, joined here
                name = f"{job_id}-whole.mp4"
                try:
                    if session is None:
                        raise RuntimeError("the backend went away before the result came back")
                    path = self.cache / name
                    self._wait_live(job_id)
                    self._join_parts(session, job_id, list(shas), path, path.with_suffix(".mp4.part"), whole=True)
                    self._say_transfer(job_id)
                except (OSError, RuntimeError, ServerError, ValueError) as exc:
                    if self._line_down(exc, job_id):
                        return
                    failed = f"The result could not be brought to this computer: {exc}"
                    full = full or getattr(exc, "errno", None) in (errno.ENOSPC, errno.EDQUOT)
                    continue
                for piece in self.cache.glob(f"{job_id}-part*.mov*"):
                    piece.unlink(missing_ok=True)
                self.on_here(*shas)
                from core import video_pipe
                video_pipe.note_parts(name, list(shas))              # Upscale works on these pieces where the backend holds them
                outputs["video"].append({"filename": name, "subfolder": "", "type": "temp", "kind": "video"})
                continue
            for sha in shas:
                name = sha + EXT.get(kind, "")
                path = self.cache / name
                try:
                    if not path.is_file():
                        if session is None:
                            raise RuntimeError("the backend went away before the result came back")
                        tmp = path.with_suffix(path.suffix + ".part")
                        session.conn.download(sha, tmp)
                        self._sign(job_id, tmp)
                        tmp.replace(path)
                        took = getattr(session.conn, "last_download", None)
                        if took and took["seconds"] > 0:
                            mb = took["bytes"] / 1e6
                            _log_notes([f"Transfer: the result came to this computer: {mb:.1f} MB in {took['seconds']:.1f} s "
                                        f"({mb / took['seconds']:.1f} MB/s) in {took.get('pieces', 1)} pieces; the backend took "
                                        f"{took.get('wait_avg', 0):.1f} s on average (at most {took.get('wait_max', 0):.1f} s) to start each piece, "
                                        f"then each piece arrived at {took.get('read_rate', 0) / 1e6:.2f} MB/s; over "
                                        + " and ".join(("the direct port " + r) if ":" in r else r for r in took.get("routes", []))
                                        + ("" if any(":" in r for r in took.get("routes", [])) or not getattr(session, "direct_why", "")
                                           else f" (not the direct port: {session.direct_why})")])
                except (OSError, RuntimeError, ServerError) as exc:
                    if self._line_down(exc, job_id):
                        return                         # the result stays on the backend: tried again on the next beat
                    failed = f"The result could not be brought to this computer: {exc}"
                    full = full or getattr(exc, "errno", None) in (errno.ENOSPC, errno.EDQUOT)
                    continue
                key = "images" if kind == "picture" else kind
                outputs[key].append({"filename": name, "subfolder": "", "type": "temp", "kind": kind})
        if outputs["video"] and not failed:
            self._keep_clean(session, (job.get("results") or {}).get("clean"), outputs["video"][0])
        with self.lock:
            self.jobs[job_id]["outputs"] = outputs
            self.jobs[job_id].pop("fetch_again", None)
            if failed and full:                    # room can be made: the backend still has it, so it is asked for again now and then
                failed += ". Free some room on this computer: the result is then fetched by itself."
                self.jobs[job_id].update(outputs=None, fetch_again=time.monotonic() + self.FULL_WAIT)
            if failed:
                if self.jobs[job_id].get("logged") != failed:         # a full disk is tried again every few seconds: written once
                    from core import log
                    self.jobs[job_id]["logged"] = failed
                    log.warning("Run", f"Job {job_id[:8]}: {failed}")
                own = (job.get("error") or {}).get("reason") if job.get("state") == "failed" else ""       # the run's own failure comes first
                self.jobs[job_id]["seen"] = dict(job, state="failed", error={**(job.get("error") or {}), "message": f"{own} {failed}".strip()})

    def _keep_clean(self, session, shas, video: dict) -> None:
        """The same clip before its look and watermark, when the run kept one: Continuity takes the next scene's start from it."""
        for sha in (shas or [])[:1]:
            path = self.cache / (sha + ".mp4")
            try:
                if not path.is_file():
                    tmp = path.with_suffix(".mp4.part")
                    session.conn.download(sha, tmp)
                    tmp.replace(path)
            except (OSError, RuntimeError, ServerError, AttributeError) as exc:
                _log_notes([f"Continuity: the frames as generated could not be brought to this computer ({exc}). A scene that continues from this one starts from the finished video."])
                return
            self.on_here(sha)
            from core import video_pipe
            video_pipe.inherit_raw({"filename": path.name, "subfolder": "", "type": "temp"}, video["filename"])

    FULL_WAIT = 20.0                                    # seconds between tries while this computer's disk is full
    FETCH_TRIES = 300                                   # beats a finished result is waited for while the line is down

    def _line_down(self, exc, job_id: str) -> bool:
        """Whether a failed copy is only the connection being gone (so it is tried again), for a while."""
        if isinstance(exc, CorruptDownload):             # not a dead line: a few more tries, then the result is reported as failed
            with self.lock:
                entry = self.jobs[job_id]
                entry["corrupt_tries"] = entry.get("corrupt_tries", 0) + 1
                return entry["corrupt_tries"] < 3
        net = (errno.ECONNRESET, errno.ECONNREFUSED, errno.ECONNABORTED, errno.EPIPE, errno.ETIMEDOUT, errno.EHOSTUNREACH,
               errno.ENETUNREACH, errno.ENETDOWN, errno.EHOSTDOWN)
        local = (isinstance(exc, OSError) and not isinstance(exc, (ConnectionError, TimeoutError, socket.gaierror))
                 and exc.errno is not None and exc.errno not in net)       # this computer cannot write the file (full, no room, no folder, a bad disk): asking again will not help
        down = (isinstance(exc, OSError) and not local) or (isinstance(exc, ServerError) and exc.status == 0) or "went away" in str(exc)
        if not down:
            return False
        with self.lock:
            entry = self.jobs[job_id]
            entry["fetch_tries"] = entry.get("fetch_tries", 0) + 1
            return entry["fetch_tries"] < self.FETCH_TRIES

    def _follow(self) -> None:
        while not self.stop.wait(POLL):
            try:
                self._beat()
            except Exception:  # noqa: BLE001 -- the follower is the only thing that brings a finished run back: it must outlive any one failure
                import logging
                logging.getLogger(__name__).exception("Following the runs failed once; going on.")

    def _beat(self) -> None:
        with self.lock:
            live = [jid for jid, j in self.jobs.items() if j["seen"].get("state") in LIVE
                    or (_brings(j["seen"]) and j["outputs"] is None and "fetch_again" not in j)]
            live += [jid for jid, j in self.jobs.items() if jid not in live and j.get("fetch_again", float("inf")) <= time.monotonic()]
            elsewhere = [(jid, j["lost_on"]) for jid, j in self.jobs.items() if j.get("lost_on") is not None]
        if not (live or elsewhere):
            return
        session = self.session_of()
        if session is None:
            return
        live += [jid for jid, asked in elsewhere if asked is not session and jid not in live]       # another backend is connected: it may be the one that has it
        for jid in live:
            try:
                job = session.conn.job(jid)
            except ServerError as exc:
                if exc.status == 404:
                    with self.lock:
                        self.jobs[jid]["lost_on"] = session
                    self._update(jid, {"state": "failed", "error": {"message": "The connected backend does not know this run: it restarted, or the run "
                                                                               "is on another backend. Connect to that one again to get the result."}})
                continue
            except OSError:
                break                              # the line is down; try again on the next beat
            with self.lock:
                self.jobs[jid].pop("lost_on", None)
                hard = self.jobs[jid].pop("stop_later", None)
            if hard is not None and job.get("state") in LIVE:
                try:
                    job = session.conn.cancel(jid, soft=not hard)
                except (ServerError, OSError):
                    with self.lock:
                        self.jobs[jid]["lost_on"], self.jobs[jid]["stop_later"] = NOWHERE, hard       # asked again on the next beat
                    continue
            try:
                self._update(jid, job)
            except Exception as exc:  # noqa: BLE001 -- one run's trouble must not stop the others; after a few tries the run says why it is stuck
                import logging
                logging.getLogger(__name__).exception("Run %s could not be followed", jid)
                with self.lock:
                    entry = self.jobs.get(jid)
                    if entry is None:
                        continue
                    entry["follow_errors"] = entry.get("follow_errors", 0) + 1
                    give_up = entry["follow_errors"] >= 5
                if give_up:
                    with self.lock:
                        self.jobs[jid]["seen"] = dict(job, state="failed", error={"message": f"The run finished, but this computer could not follow it: {type(exc).__name__}: {exc}"})
                    self._say(jid)

    def close(self) -> None:
        self.stop.set()

    def wait(self, job_id: str, seconds: float) -> dict:
        """For tests and scripts: block until the run ends."""
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            got = self.get(job_id)
            if got and got["state"] not in LIVE and (got["state"] != "done" or got["outputs"] is not None):
                return got
            time.sleep(0.1)
        raise TimeoutError(job_id)


def _brings(job: dict) -> bool:
    """Whether an ended run has something for this computer: a finished one, or a streamed one that failed after some of its chunks were made."""
    return job.get("state") == "done" or (job.get("state") == "failed" and bool((job.get("results") or {}).get("video_parts")))


def _log_notes(notes) -> None:
    """What the job's modules said, into the FunUI log, as v5 modules wrote it there themselves."""
    try:
        from core import log
    except Exception:  # noqa: BLE001  the log is a nicety; a run never fails over it
        return
    for note in notes:
        module, _, text = str(note).partition(": ")
        source = f"FunUI {module}" if text else "FunUI"
        if log_policy.alert(note):
            log.alert(source, text or note)
        elif log_policy.xverbose or log_policy.generation_report(text):
            log.info(source, text or note)
