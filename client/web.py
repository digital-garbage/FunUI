"""The UI on its own: serves the app and everything that lives on this computer, with no torch and no backend.

Projects, media, shortcuts, story and settings stay here. Generation goes to a
backend, found on open without asking (client/find.py); while none is found
the app still opens and works, and says where it looked.

    python -m client ui [--port 8189] [--state ~/.funui-client]
"""

import asyncio
import json
import os
import re
import threading
from pathlib import Path
from typing import Optional

from aiohttp import web

from shared import access, alone as only_one, answers
from . import find, launch, stations
from .delivered import Delivered
from .runs import Runs

P = "/fun"
BOOT = __import__("uuid").uuid4().hex             # this run of the app


def _base(session) -> str:
    return getattr(getattr(session, "conn", None), "base", "") or ""


def _answers(session) -> bool:
    try:
        session.conn._json("GET", "/api/health", timeout=5)
        return True
    except Exception:  # noqa: BLE001 -- whatever went wrong, it did not answer
        return False


def _started_and_busy(session) -> bool:
    """Whether this is a backend the app started itself, with a run going or waiting, or pip changing its packages: closing it would lose the
    run, or leave a backend that does not start."""
    child = getattr(session, "child", None)
    if child is None or child.poll() is not None:
        return False
    try:
        said = session.conn._json("GET", "/api/health", timeout=3)
        return bool(said.get("busy") or said.get("held"))
    except Exception:  # noqa: BLE001 -- alive but not answering: it may be deep in a step
        return True


class Backend:
    """The one backend this UI talks to, or none. Swapped whole, never edited in place."""

    def __init__(self, state: Path, install_file: Path, finder=find.find):
        self.state, self.install_file, self.finder = Path(state).expanduser(), Path(install_file).expanduser(), finder
        self.lock = threading.Lock()
        self.looking = threading.Lock()     # one search at a time: two at once would each start a backend on this computer
        self.session: Optional[launch.Session] = None
        self.phase = "searching"            # searching, connected, none
        self.how = ""
        self.where = ""
        self.tried = []
        self.memory = find.Memory(self.state)
        self.caps_error = ""
        self.misses = 0                     # checks in a row the backend did not answer
        self.stopped = False                # stopped from the app: not looked for again until asked
        self.attempt = None                 # the connection being opened now: {"cancelled": bool}
        self.lost = None                    # a remote backend that went silent and is being reached again (see `lose`)
        self.kept = []                      # backends this app started that were still working when another was connected: left to finish
        self.sync = None                    # the Media bin's line to the connected backend (client.sync.MediaSync)
        self.delivered = Delivered(self.state / "delivered.json")

    def search(self, remote_too: bool = True) -> None:
        with self.lock:
            self._drop_lost()
            self.stopped = False
        with self.looking:
            self._search(remote_too)

    def lose(self, session) -> bool:
        """The connected backend went silent. A remote one is reached again, and nothing else takes its place meanwhile; -> False for one on this
        computer, which is looked for instead."""
        remote = None if session.mode == "local" else getattr(session, "remote", None) or self.memory.get().get("last_remote")
        here = self._one_here() if remote else False
        with self.lock:
            if self.session is not session:
                return True                                  # another connection was made meanwhile
            if not remote:
                self._set(None, "", ["The backend stopped answering. Looking again."])
                return False
            self._set(None, "", [f"{find.describe(remote)} stopped answering."])
            self._reach_again(remote, here)
        return True

    def _one_here(self) -> bool:
        """Whether this computer has a backend to switch to: running, or installed."""
        if find.installed_backend(self.install_file) is not None or any(getattr(s, "child", None) is not None and s.child.poll() is None for s in self.kept):
            return True
        for port in {find.DEFAULT_PORT, *self.memory.get().get("ports", [])}:
            found = find._running(port, 0.3)
            if found is not None:
                found.close()
                return True
        return False

    def _reach_again(self, remote: dict, here: bool) -> None:
        """Under the lock: start the tries."""
        self._drop_lost()
        self.lost = {"remote": remote, "tries": 0, "gave_up": False, "why": "", "here": here, "let_go": threading.Event()}
        self.phase, self.stopped = "reconnecting", False
        threading.Thread(target=self._tries, args=(self.lost,), daemon=True, name="funui-reconnect").start()

    def _drop_lost(self) -> None:
        if self.lost is not None:
            self.lost["let_go"].set()
            self.lost = None

    def _tries(self, lost: dict) -> None:
        name = find.describe(lost["remote"])
        for n in range(1, RECONNECT_TRIES + 1):
            with self.lock:
                if self.lost is not lost:
                    return
                lost["tries"] = n
            try:
                session = find.reach(lost["remote"], self.state / "known_hosts")
                session.remote = lost["remote"]
            except find.NewHost as exc:                      # another machine answers at that address: only the person can accept it, so more tries change nothing
                lost["why"] = str(exc)
                break
            except Exception as exc:  # noqa: BLE001 -- whatever went wrong, it is the reason that is shown
                lost["why"] = _plain_failure(exc)
            else:
                with self.lock:
                    wanted = self.lost is lost
                    if wanted:
                        self._set(session, "remote", [f"Reconnected to {name}."])
                if not wanted:
                    session.close()                          # let go while it was opening
                else:
                    self._note_lag(session)
                return
            if n < RECONNECT_TRIES and lost["let_go"].wait(RECONNECT_WAIT):
                return
        with self.lock:
            if self.lost is lost:
                lost["gave_up"] = True
                self.phase, self.stopped = "none", True
                self.tried = [f"{name} could not be reached again: {lost['why']}"]

    def let_go(self) -> None:
        """Cancel: the tries end and nothing starts on its own. The backend stays remembered, for Reconnect and for the next start."""
        with self.lock:
            if self.lost is None:
                return
            name = find.describe(self.lost["remote"])
            self._drop_lost()
            self.phase, self.stopped = "none", True
            self.tried = [f"Reconnecting to {name} was ended."]

    def try_again(self) -> None:
        with self.lock:
            if self.lost is not None and self.lost["gave_up"]:
                self._reach_again(self.lost["remote"], self.lost["here"])

    def switch_here(self) -> None:
        """Give the silent remote backend up for the one on this computer. The remote one stays remembered."""
        with self.lock:
            self._drop_lost()
            self.phase = "searching"
        self.search(remote_too=False)

    def _give_up_on_silent(self) -> None:
        """A backend this app started that stays silent for SILENT_LOOKS looks in a row hangs: it is closed, so a new one can take its place."""
        for held in [self.session, *self.kept]:
            child = getattr(held, "child", None)
            if child is None or child.poll() is not None:
                continue
            held.silent = 0 if _answers(held) else getattr(held, "silent", 0) + 1
            if held.silent >= SILENT_LOOKS:
                held.close()

    def _search(self, remote_too: bool = True) -> None:
        self._give_up_on_silent()
        with self.lock:
            if self.stopped:
                return
            for held in [self.session, *self.kept]:
                child = getattr(held, "child", None)
                if child is not None and child.poll() is None:        # started by this app and still there, however busy: never a second one beside it
                    self._set(held, "started", ["The backend on this computer is running."])
                    return
        started_with = self.session
        got = self.finder(self.state, self.install_file, ssh_known_hosts=self.state / "known_hosts", remote_too=remote_too)
        with self.lock:
            if self.stopped or self.session is not started_with:             # a connection was made while this looked: that one stays
                if got.session is not None:
                    got.session.close()
                return
            self._set(got.session, got.how, got.tried)

    def _own(self, session):
        """`session`, or the one this app already holds for the same address: a backend it started stays the one it started."""
        base = _base(session)
        for held in [self.session, *self.kept]:
            if base and held is not None and held is not session and held.mode == session.mode == "local" and _base(held) == base:
                return held
        return session

    def _set(self, session, how, tried, leave_busy=True) -> None:
        """`leave_busy`: a backend this app started that still works on a run is left to finish instead of closed."""
        if session is not None:
            session = self._own(session)
        old, self.session = self.session, session
        self.kept = [s for s in self.kept if s is not session]
        if old is not None and old is not session:
            if leave_busy and _started_and_busy(old):
                self.kept.append(old)
                tried = [*tried, "The backend on this computer is still working on a run, so it was left to finish. Look again on this computer to go back to it."]
            else:
                old.close()
        self._sync_to(session)
        self.how = how
        self.tried = [t for t in tried if session is None or not t.startswith("No backend is ")]      # connected: the misses on the way here are not news
        self.phase = "connected" if session is not None else "none"
        if session is not None:
            self._drop_lost()
        self.where = session.conn.base if session is not None and session.conn is not None else ""
        if session is not None and session.mode == "local" and self.where.startswith("http://127.0.0.1:"):
            try:
                self.memory.remember_port(int(self.where.rsplit(":", 1)[1]))
            except ValueError:
                pass

    def _sync_to(self, session) -> None:
        """The Media bin follows the connected backend: its files go up in the background (a job needing one moves it to the front)."""
        if self.sync is not None:
            old, self.sync = self.sync, None
            threading.Thread(target=old.stop, daemon=True).start()
        if session is None or session.conn is None:
            return
        try:
            from core import config, media
            from .sync import MediaSync
            sync = MediaSync(config.MEDIA_DIR, self.state, session.conn,
                             keep=lambda p: p.parent == config.MEDIA_DIR and media.is_id(p.stem), quiet=media.exports, listed=media.shown)
            sync.start()
            self.sync = sync
            threading.Thread(target=self._resume_sync, args=(sync,), daemon=True).start()
        except Exception:                                    # no bin to send is no reason to refuse a connection
            self.sync = None

    def _resume_sync(self, sync) -> None:
        """Sending starts by itself on every connection, and after a restart carries on where it stopped (the server keeps what arrived of a half-sent
        file). The bin is looked at again every few seconds so a new file goes up without the page open, and a backend that restarted or was replaced
        is asked again what it holds."""
        boot, first = None, True
        while not sync._stop.is_set() and self.sync is sync:
            try:
                now = str((sync.conn.health() or {}).get("boot") or "")
            except Exception:  # noqa: BLE001 -- not answering: nothing is counted as failed meanwhile, the next look tries again
                now = None
            try:
                sync.scan()
                if now is not None and (first or now != boot):
                    sync.check_server()                       # first look on this connection, or the backend started again: what it holds is asked again
                    boot, first = now, False
            except Exception:  # noqa: BLE001
                pass
            sync._stop.wait(12.0)

    def _bin_scan(self):
        """A MediaSync with no backend, only to look at the folder: every file of the bin is on this computer and nowhere else."""
        scan = getattr(self, "_local_scan", None)
        if scan is None:
            from core import config, media
            from .sync import MediaSync
            scan = self._local_scan = MediaSync(config.MEDIA_DIR, self.state, None, keep=lambda p: p.parent == config.MEDIA_DIR and media.is_id(p.stem), quiet=media.exports, listed=media.shown)
        return scan

    def media_where(self) -> dict:
        """{file name: {where, sent, size}} for the bin's files, at once: the folder is looked at (hashes are cached) and the backend's answers are
        the last known ones; asking it again goes on in the background, so a slow or dead backend never holds the page."""
        sync = self.sync
        if sync is None:
            scan = self._bin_scan()
            scan.scan()
            return {"connected": False, "files": {e["name"]: {"where": "local", "sent": 0, "size": e["size"], "error": "", "quiet": e["quiet"]} for e in scan.listing() if e["name"]}}
        sync.scan()
        self._ask_again(sync)
        return {"connected": True, "progress": sync.progress(), "files": {e["name"]: {"where": e["where"], "sent": e["sent"], "size": e["size"], "error": e["error"], "quiet": e["quiet"], "asked": e["asked"]}
                                              for e in sync.listing() if e["name"]}}

    def _ask_again(self, sync) -> None:
        if getattr(sync, "asking", False):
            return
        sync.asking = True

        def work():
            try:
                sync.check_server()
            except Exception:  # noqa: BLE001 -- the next look tries again
                pass
            finally:
                sync.asking = False
        threading.Thread(target=work, daemon=True, name="funui-media-check").start()

    def held(self) -> str:
        """Why the app must not close or restart now: a backend it started, which ends with it, is changing its Python packages. Or ""."""
        for session in [self.session, *self.kept]:
            child = getattr(session, "child", None)
            if child is None or child.poll() is not None:
                continue
            try:
                why = str(session.conn._json("GET", "/api/health", timeout=3).get("held") or "")
            except Exception:  # noqa: BLE001 -- it does not answer: nothing is known that speaks against it
                continue
            if why:
                return why
        return ""

    def done_with(self) -> list:
        """The results this computer has, which the backend need not keep; never a file of the media bin, which a run may need there."""
        sync = self.sync
        mine = {e["sha256"] for e in sync.listing() if e["name"]} if sync is not None else set()
        return [sha for sha in self.delivered.all() if sha not in mine]

    def media_sync_run(self) -> dict:
        """The Sync button: look at the folder again, forget every file's earlier failure, ask the backend about each file and send what it lacks."""
        sync = self.sync
        if sync is None:
            return {"connected": False, "files": {}}
        with sync._lock:
            for e in sync.entries.values():
                e.error = ""
        sync.scan()
        self._ask_again(sync)
        return self.media_where()

    def look_here(self) -> None:
        """A quick look for a backend already running on this computer; starts nothing, reaches nothing remote."""
        ports = [find.DEFAULT_PORT] + [p for p in self.memory.get().get("ports", []) if p != find.DEFAULT_PORT]
        for port in ports:
            session = find._running(port, 0.5)
            if session is not None:
                with self.lock:
                    if self.session is None:
                        self._set(session, "running", [f"Found a backend running on this computer (port {port})."])
                return

    def connect(self, remote: dict, trust=None, attempt=None) -> None:
        session = find.reach(remote, self.state / "known_hosts", trust)
        session.remote = remote
        with self.lock:                                      # Cancel and success settle under one lock: exactly one of them wins
            if attempt is not None and attempt.get("cancelled"):
                session.close()                              # the person pressed Cancel while it was still opening: nothing stays open
                raise RuntimeError("Connecting was cancelled.")
            if attempt is not None:
                attempt["done"] = True
            self.stopped = False
            self._set(session, "remote", [f"Connected to {find.describe(remote)}."])
        self.memory.remember_remote(remote)
        threading.Thread(target=self._note_lag, args=(session,), daemon=True).start()

    def _note_lag(self, session) -> None:
        """A backend on other code than this app is only said so, in the connection's notes. It is never moved on its own: the person decides
        (a notice asks), because a backend that restarts for an update may not come back."""
        try:
            from core import update as u
            from . import code_sync
            lag = code_sync.lag(self, u._current_branch(), u._current_commit())
            say = f"{lag['say']} Press Update on this notice to switch it." if lag.get("behind") else ""
        except Exception:  # noqa: BLE001 -- never a reason to lose the connection
            return
        if say:
            with self.lock:
                if self.session is session:
                    self.tried.append(say)

    def disconnect(self) -> None:
        with self.lock:
            here = self.session is not None and self.session.mode == "local"
            self.stopped = self.stopped or here or self.lost is not None          # a backend on this computer would be found again within seconds
            self._drop_lost()
            self._set(None, "", ["Disconnected. Look again to go back to the backend on this computer." if here else "Disconnected."])
        self.memory.forget_remote()

    def close(self) -> None:
        with self.lock:
            self._drop_lost()
            if self.session is not None:
                self.session.close()
            self.session = None
            for left in self.kept:
                left.close()
            self.kept = []
        self._sync_to(None)

    def forget(self) -> None:
        """Let go of the last remote backend: it is not reached again at the next start, and nothing looks for a backend until asked."""
        with self.lock:
            self.memory.forget_last()
            self.stopped = True
            if self.lost is not None:
                self._drop_lost()
                self.phase = "none"
            self.tried = [t for t in self.tried if "last remote backend" not in t]

    def public(self) -> dict:
        data = self.memory.get()
        remote, last = data.get("remote"), data.get("last_remote")
        with self.lock:
            lost = self.lost and {"name": find.describe(self.lost["remote"]), "of": RECONNECT_TRIES, **{k: self.lost[k] for k in ("tries", "gave_up", "why", "here")}}
            return {"lost": lost, "stopped": self.stopped, "phase": self.phase, "how": self.how, "where": self.where, "tried": self.tried,
                    "mode": self.session.mode if self.session else "", "remembered": find.describe(remote) if remote else "",
                    "last": find.describe(last) if last else ""}


# Screens this client answers itself, listed by /api/modules beside the backend's modules (a screen whose module is absent stays hidden).
LOCAL_SCREENS = ("render", "refsheet", "interpolate", "training_lora", "taste")

def _remote_from(body: dict) -> dict:
    kind = body.get("kind")
    if kind == "ssh":
        host = str(body.get("host") or "").strip()
        if not host:
            raise ValueError("Give the address of the machine to reach over SSH.")
        user, _, bare = host.rpartition("@")
        out = {"kind": "ssh", "host": bare, "user": user or str(body.get("user") or "")}
        for k in ("port", "server_port"):
            if body.get(k):
                out[k] = int(body[k])
        if body.get("identity"):
            out["identity"] = str(body["identity"])
        if body.get("jump"):
            out["jump"] = str(body["jump"])
        return out
    if kind == "url":
        address = str(body.get("address") or "").strip()
        if not address:
            raise ValueError("Paste the link the backend printed.")
        if not re.match(r"https?://[^\s/?#]", address, re.I):
            raise ValueError("That is not a link to a backend. Paste the whole link it printed: it starts with http:// or https://.")
        return {"kind": "url", "address": address, "key": str(body.get("key") or "")}
    raise ValueError("Pick SSH or a link.")


def _is_cut(session, exc: Exception) -> bool:
    """Whether a check failed because nothing takes the call: a busy backend is slow, but still takes it."""
    if session.mode != "local":
        return getattr(exc, "status", None) == 0 and not getattr(exc, "lost", False)
    child = getattr(session, "child", None)                    # one here is gone when its port is closed; one the app started may be on its way up again
    return getattr(exc, "refused", False) and (child is None or child.poll() not in (None, launch.RESTART_CODE))


def _plain_failure(exc: Exception) -> str:
    """Why a connection did not open, with what to do about it."""
    why = str(exc)
    if "refused" in why.lower():
        return "Nothing answers at that address and port. Check that the backend is running there and that the port is right."
    if "not known" in why or "getaddrinfo" in why or "No address" in why:
        return "No machine is known by that name. Check the address."
    if "timed out" in why.lower():
        return "The machine did not answer in time. Check the address, and that its port is open to this computer."
    return why


SILENT_LOOKS = 3                            # searches in a row a backend this app started may stay silent before it is closed
MISSES = 3                                  # missed checks in a row before the link is given up
RECONNECT_TRIES = 10                        # a remote backend that went silent is reached this often before it is given up
RECONNECT_WAIT = 5                          # seconds between two of those tries
BUSY_MISSES = 40                            # while a run is on (or its result is on the way back) the backend is busy, not gone: far more patience
BUSY_WAIT = 30                              # seconds a check may take then
NO_BACKEND = "No backend is connected. FunUI looked on this computer and for the last remote one; connect one in Settings."


def _caps(backend: Backend, fresh: bool = False) -> dict:
    session = backend.session
    backend.caps_error = ""
    if session is None or session.conn is None:
        return {}
    import time
    kept = getattr(backend, "caps_kept", None)          # (session, caps, when): the last good answer of this connection
    have = kept[1] if kept and kept[0] is session else None
    changed = getattr(backend, "caps_changed", False)          # the backend wrote a file of its own since (a LoRA in training)
    if have is not None and (changed or (fresh and time.monotonic() - kept[2] > 3.0)):
        try:                                             # asked for the files right now (a menu was opened): wait for the backend's own answer
            backend.caps_changed = False
            got = session.conn.capabilities(timeout=8.0)
            backend.caps_kept = (session, got, time.monotonic())
            return got
        except (OSError, RuntimeError):
            backend.caps_changed = changed
            return have
    if have is not None:
        if time.monotonic() - kept[2] > 3.0 and not getattr(backend, "caps_refreshing", False):
            backend.caps_refreshing = True                # stale-while-revalidate: the page gets the last answer now, the new one lands for the next call

            def refresh():
                try:
                    got = session.conn.capabilities()
                    backend.caps_kept = (session, got, time.monotonic())
                except (OSError, RuntimeError):
                    pass                                  # busy or restarting: the last answer stays
                finally:
                    backend.caps_refreshing = False
            threading.Thread(target=refresh, daemon=True, name="funui-caps").start()
        return have
    try:
        got = session.conn.capabilities(timeout=5.0)          # nothing known yet: a hung backend must not hold the page for a minute
        backend.caps_kept = (session, got, time.monotonic())
        return got
    except (OSError, RuntimeError) as exc:
        backend.caps_error = str(exc)           # a connected backend that will not say what it can do: the reason is shown
        return {}


def session_json(backend, path):
    return backend.session.conn._json("GET", path)


def _own_caps() -> dict:
    from . import catalog
    return {"families": dict(catalog.family_decls()), "modules": sorted(catalog.module_decls()), "models": []}


def _editor_caps(backend: Backend, fresh: bool = False) -> dict:
    """What the editor works from: the client's own declarations (models, features, their settings and defaults), with the connected backend's
    answer laid over them (the files it holds, what it can run, hardware). `live` says whether the backend answered. The editor never
    waits for a backend to edit a plain setting; only what depends on its files or add-ons reads them from `models` and the rest of its answer."""
    mine = _own_caps()
    got = _caps(backend, fresh)
    if not got:
        return {**mine, "live": False}
    return {**mine, **got, "families": {**mine["families"], **(got.get("families") or {})}, "live": True}


def _pipeline_answer(slots, caps, backend=None, scene_prompt=False) -> dict:
    answer = stations.plan(stations.regroup(slots, caps), caps, scene_prompt)
    if not caps.get("live"):
        why = backend.caps_error if backend is not None and backend.session is not None and backend.caps_error else ""
        answer.update(incomplete=[f"The backend is connected but did not answer what it can do: {why}" if why else NO_BACKEND], queueable=False, prompt=None, skipped=[])
    return answer


STREAMED = ("chat_stream", "chat_attach")          # module answers that are sent as they form (server-sent events)


def _own_log() -> dict:
    """What this app itself said (core.log), in the shape the backend gives its log."""
    import time
    from core import config, log
    tone = {log.CRITICAL: "error", log.WARNING: "warn", log.ALERT: "warn"}
    lines, tones = [], []
    for entry in log.history():
        try:
            when = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(float(entry.get("at") or 0)))
        except (TypeError, ValueError, OverflowError, OSError):
            when = ""
        said = f"{when} {log.line(entry.get('level') or log.INFO, entry.get('source') or '', str(entry['message']))}".strip().splitlines()
        lines += said
        tones += [tone.get(entry.get("level"), "plain")] * len(said)
    return {"lines": lines, "tones": tones, "path": str(config.LOG_FILE), "detail": "The app has nothing to report."}


async def _stream_through(req, conn, path, body, head):
    """A module's server-sent answer, passed on line by line as the backend writes it."""
    import urllib.error
    import urllib.request
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue = asyncio.Queue()
    stop = threading.Event()

    def pump():
        try:
            h = {"Accept": "text/event-stream", **(head or {})}
            if conn.key:
                h["Authorization"] = f"Bearer {conn.key}"
            request = urllib.request.Request(conn.base + path, data=body or None, method=req.method, headers=h)
            with conn.opener.open(request, timeout=3600) as resp:
                loop.call_soon_threadsafe(queue.put_nowait, ("head", resp.status, resp.headers.get("Content-Type", "")))
                for line in resp:
                    if stop.is_set():
                        break
                    loop.call_soon_threadsafe(queue.put_nowait, ("line", line))
        except urllib.error.HTTPError as exc:               # the backend's own refusal (its status and words), not a broken line
            try:
                data = exc.read()
            except Exception:  # noqa: BLE001
                data = b""
            loop.call_soon_threadsafe(queue.put_nowait, ("refused", exc.code, data, exc.headers.get("Content-Type", "application/json")))
        except Exception as exc:  # noqa: BLE001 -- said to the page
            loop.call_soon_threadsafe(queue.put_nowait, ("fail", str(exc)))
        loop.call_soon_threadsafe(queue.put_nowait, ("end",))
    threading.Thread(target=pump, daemon=True, name="funui-module-stream").start()
    resp = None
    try:
        while True:
            item = await queue.get()
            if item[0] == "head":
                if item[2].startswith("text/event-stream"):
                    resp = web.StreamResponse(headers={"Content-Type": "text/event-stream", "Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
                    await resp.prepare(req)
                continue
            if item[0] == "line":
                if resp is None:                              # not a stream (an error answer as JSON): collect the rest
                    resp = web.StreamResponse(headers={"Content-Type": "application/json"})
                    await resp.prepare(req)
                await resp.write(item[1])
            elif item[0] == "refused":
                if resp is None:
                    return web.Response(status=item[1], body=item[2], content_type=item[3].split(";")[0] or "application/json")
            elif item[0] == "fail":
                if resp is None:
                    return web.json_response({"error": item[1]}, status=502)
                await resp.write(("data: " + json.dumps({"kind": "result", "result": {"ok": False, "reply": "", "status": item[1]}}) + "\n\n").encode())
            else:
                break
    except (ConnectionResetError, asyncio.CancelledError):
        stop.set()
        raise
    if resp is None:
        return web.json_response({"error": "The backend sent nothing."}, status=502)
    await resp.write_eof()
    return resp


LOCAL_HOSTS = {"localhost", "127.0.0.1", "[::1]", "::1"}


APP_COOKIE = "funui_app_key"            # not the backend's: cookies do not know ports, and both may run on one machine
NEED_LINK = """<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>FunUI</title>
<body style="font-family:sans-serif;max-width:32em;margin:4em auto;padding:0 1em;line-height:1.5">
<h1>FunUI needs its link</h1><p>From another machine FunUI opens only with the link it printed when it started.
Open that link once in this browser, and after that this address just works.</p></body>"""


def who_may(key: str = ""):
    """The rule for every request. Without a `key` this app is for the browser on this computer only. With one (--remote, --address) other
    machines may use it too, once their browser has opened the link that holds the key."""
    @web.middleware
    async def rule(req, handler):
        host = req.headers.get("Host", "").lower()
        name = host.split("]")[0] + "]" if host.startswith("[") else host.rsplit(":", 1)[0]
        if key and not access.is_local(req):
            given = req.query.get("key") if req.path in (P, P + "/") else None
            if given is not None and access.same(given, key):
                answer = web.HTTPFound(P + "/")
                answer.set_cookie(APP_COOKIE, key, max_age=400 * 24 * 3600, httponly=True, samesite="Strict",
                                  secure=req.secure or req.headers.get("X-Forwarded-Proto") == "https")
                raise answer
            if not access.same(req.cookies.get(APP_COOKIE) or "", key):
                if req.path in ("/", P, P + "/"):
                    return web.Response(text=NEED_LINK, content_type="text/html", status=403)
                return web.json_response({"error": "FunUI needs its link: open the one it printed when it started."}, status=401)
        elif name not in LOCAL_HOSTS:           # a name that points here from the internet is how a page of another site reaches in
            return web.json_response({"error": "This app answers only on this computer."}, status=403)
        origin = req.headers.get("Origin")
        if origin is not None:                 # a browser sends none for its own page's plain reads; "null" is a sandboxed page
            from urllib.parse import urlsplit
            if urlsplit(origin).netloc.lower() != host:
                return web.json_response({"error": "This request came from another site, so it was refused."}, status=403)
        return await handler(req)
    return rule


def _say_broke(what: str, exc: BaseException) -> None:
    from core import log
    log.broke(what, exc, doing="answering the page")


def build_app(backend: Backend, cache: Optional[Path] = None, key: str = "") -> web.Application:
    from core import media, routes as core_routes
    app = web.Application(client_max_size=1 << 30, middlewares=[who_may(key), answers.middleware(_say_broke)])
    app.on_response_prepare.append(answers.mark_started)
    table = web.RouteTableDef()
    sockets = {}                                   # each open page's line, with the id the page gave itself
    loop_box = {}

    def broadcast(event: dict) -> None:
        loop = loop_box.get("loop")
        if loop is None:
            return
        import json as _json
        text = _json.dumps(event)
        for ws in list(sockets):
            loop.call_soon_threadsafe(asyncio.ensure_future, ws.send_str(text))

    from core import config as core_config
    results = Path(cache or backend.state / "results")
    temp = backend.state / "temp"
    for folder in (results, temp):
        folder.mkdir(parents=True, exist_ok=True)
    core_config.LOCAL_DIRS.update({"output": results, "temp": temp})
    alone = only_one.take(backend.state, "app")                                  # another window's app on the same folder still needs its results
    from . import caches
    if alone:
        try:
            caches.clear(temp)                     # what was generated is gone at the next start, except what is on a project's timeline
        except OSError as exc:
            from core import log
            log.warning("files", f"A project could not be read ({exc}), so the generated files of earlier sessions were all kept.")
    runs = Runs(temp, lambda: backend.session, broadcast, backend.delivered.add)
    from . import taste, taste_routes
    taste.ROOT = backend.state / "taste"
    if alone:
        taste.bring_up_to_date()
        from engine.modules.shot_camera.client import bring_up_to_date
        bring_up_to_date()
    taste_routes.register(table, P)
    caches.register(table, P, backend.state, temp, runs)
    from . import block_routes
    block_routes.register(table, P)
    from . import phrase_routes
    phrase_routes.register(table, P)
    from . import shot_routes
    shot_routes.register(table, P)
    from . import blockmap_routes
    blockmap_routes.register(table, P)
    from . import refsheet, clip_tools
    refsheet.register(table, P)
    clip_tools.register(table, P, backend, backend.delivered.add, lambda: set(sockets.values()) - {""})
    from . import training

    def trains():
        session = backend.session
        if session is None:
            return None
        try:
            found = session.conn._json("GET", "/api/addons", timeout=10).get("addons") or []
        except Exception:  # noqa: BLE001 -- an older backend, or one that does not answer now
            return None
        return any(a.get("id") == "lora_training" and a.get("state") == "installed" for a in found)

    training.register(table, P, runs.file, trains)
    from .training import run as training_run
    training_run.register(table, P, backend, _caps)
    from . import code_sync
    code_sync.register(table, P, backend, runs)
    from . import speed_test
    speed_test.register(table, P, backend, runs)

    @table.get("/view")
    async def _view(req):
        q = req.query
        kept = runs.file(q.get("filename", "")) if not q.get("subfolder") else None       # a result copied here from the backend
        if kept is not None:
            return web.FileResponse(kept, headers={"Cache-Control": "private, max-age=31536000, immutable"})
        path = training.find({"kind": "output", "filename": q.get("filename", ""), "subfolder": q.get("subfolder", ""), "type": q.get("type", "output")})
        if not path or not Path(path).is_file():
            return web.json_response({"error": "No such file on this computer."}, status=404)
        return web.FileResponse(path)

    async def off(fn, *args):
        return await asyncio.get_running_loop().run_in_executor(None, fn, *args)

    searches = __import__("concurrent.futures").futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="funui-search")       # a search can take minutes: never in the way of the rest
    probes = __import__("concurrent.futures").futures.ThreadPoolExecutor(max_workers=4, thread_name_prefix="funui-probe")

    async def probe(fn, *args):
        """The page's regular health checks have a pool of their own: a backend that never answers ties these up, never the other calls."""
        return await asyncio.get_running_loop().run_in_executor(probes, fn, *args)

    @table.get(P + "/api/pipeline")
    async def _pipeline_get(_req):
        caps = await off(_editor_caps, backend)
        family = stations.default_family(caps)
        slots = stations.slots_for(family, caps) if family else []
        return web.json_response(await off(lambda: _pipeline_answer(slots, caps, backend, scene_prompt=True)))

    @table.post(P + "/api/pipeline")
    async def _pipeline_post(req):
        try:
            body = await req.json()
        except ValueError:
            return web.json_response({"problems": ["The pipeline is not valid JSON."], "queueable": False}, status=400)
        if not isinstance(body, dict) or not isinstance(body.get("inputs") or {}, dict):
            return web.json_response({"problems": ["The pipeline request is not in the form FunUI expects."], "queueable": False}, status=400)
        action = body.get("action") or "check"
        if action != "check":
            return web.json_response({"problems": ["A model's stations stay in place; features are added on top."],
                                      "refused": ["A model's stations stay in place; features are added on top."],
                                      "queueable": False}, status=400)
        caps = await off(_editor_caps, backend)
        slots = body.get("slots") if isinstance(body.get("slots"), list) and all(isinstance(s, dict) for s in body["slots"]) else None
        if caps and not any(s.get("node") == stations.MODEL for s in slots or []):       # nothing saved yet, or not this app's stations
            family = stations.default_family(caps)
            slots = stations.slots_for(family, caps) if family else []
        was = next((s["inputs"].get("family") for s in slots or [] if s.get("id") == "model" and isinstance(s.get("inputs"), dict)), None)
        slots, refused = stations.apply_inputs(slots or [], body.get("inputs") or {})
        picked = next((s["inputs"].get("family") for s in slots if s.get("id") == "model"), None)
        if caps and picked and picked in stations.families(caps):
            fresh = stations.switch_family(slots, was, picked, caps)
            if was != picked or stations.needs_rebuild(fresh, slots):
                slots = fresh                         # another model: its own stations, values carried where they fit
            else:                                     # a project saved earlier: what each input is for comes from the model as it is now
                slots = [dict(s, roles=f["roles"]) if s.get("id") == f["id"] else s for f, s in zip(fresh, slots)]
                for s, f in zip(slots, fresh):        # and a sampler or schedule this model does not have gives way to its own
                    if s.get("id") == "sampling":
                        s["inputs"] = stations.sampling_for(picked, s.get("inputs") or {}, f["inputs"])
        answer = await off(lambda: _pipeline_answer(slots, caps, backend, scene_prompt="prompt" not in (body.get("inputs") or {})))          # it may read or prepare whole videos
        answer["refused"] = refused + answer["refused"]
        answer["queueable"] = answer["queueable"] and not refused
        return web.json_response(answer)

    @table.post(P + "/api/recipe")
    async def _recipe(req):
        """The settings a video was made with, put on the stations the page sends. `file`: {filename, subfolder, type} of a result, or {media_id} of a file in the bin."""
        from . import recipe
        from core import video_pipe
        try:
            body = await req.json()
            file, slots = body["file"], body["slots"]
            good = isinstance(file, dict) and isinstance(slots, list) and all(isinstance(s, dict) and isinstance(s.get("inputs") or {}, dict) for s in slots)
        except (ValueError, KeyError, TypeError):
            good = False
        if not good:
            return web.json_response({"error": "This needs a video and the stations to set."}, status=400)

        def work():
            if file.get("media_id"):
                path = media.path_for(str(file["media_id"]))
            else:
                path = video_pipe.comfy_path(file.get("filename"), file.get("subfolder") or "", file.get("type") or "output")
            if not path or not Path(path).is_file():
                return {"error": "This video is no longer on this computer."}, 404
            found = recipe.read(path)
            if found is None:
                return {"error": "This file holds no settings. Only a video that FunUI generated has them: not a render, and not one made with “Settings inside videos” off."}, 404
            caps = _editor_caps(backend)
            if not any(s.get("id") == "model" for s in slots):
                family = stations.default_family(caps) or found["family"]
                fresh = stations.slots_for(family, caps) if family in stations.families(caps) else []
            else:
                fresh = slots
            try:
                made, told = recipe.onto(fresh, found, caps)
            except ValueError as exc:
                return {"error": str(exc)}, 409
            return {"slots": made, **told}, 200
        answer, status = await off(work)
        return web.json_response(answer, status=status)

    @table.post(P + "/api/backend/stop")
    async def _stop_backend(req):
        """Stop backend: the backend shuts down; the app stays open and says no backend is connected."""
        session = backend.session
        if session is None:
            return web.json_response({"error": NO_BACKEND}, status=409)
        try:
            body = await req.json()
        except ValueError:
            body = {}
        drop = bool(isinstance(body, dict) and body.get("drop_queue"))
        try:
            await off(lambda: session.conn._json("POST", "/api/stop", {"drop_queue": drop, "done_with": backend.done_with()}, ok=(200, 202)))
        except Exception as exc:  # noqa: BLE001  the backend's own sentence is the answer
            busy = False
            if getattr(exc, "status", 0) == 409:           # jobs can be dropped to stop it; an install under way cannot
                try:
                    busy = not (await off(session.conn._json, "GET", "/api/health")).get("held")
                except Exception:  # noqa: BLE001
                    busy = True
            return web.json_response({"error": str(exc), "busy": busy}, status=409)
        def stopped():
            with backend.lock:
                backend.stopped = True
                backend._set(None, "", ["The backend was stopped from the app. Start it again with funui-backend, or Look again."], leave_busy=False)
        await off(stopped)                       # closing waits for the process: never on the event loop
        return web.json_response(await off(backend.public))

    @table.post(P + "/api/quit")
    async def _quit(_req):
        """Quit FunUI: the app closes, and a backend it started itself stops with it. A backend found running stays."""
        import os
        import signal
        why = await off(backend.held)
        if why:
            return web.json_response({"error": why}, status=409)
        # As Ctrl+C in its terminal would: the server closes cleanly, and closing stops a backend it started.
        asyncio.get_running_loop().call_later(0.5, os.kill, os.getpid(), signal.SIGINT)
        return web.json_response({"quitting": True, "backend_stays": backend.session is not None and backend.how != "started"})

    @table.post(P + "/api/git/restart")
    async def _restart_backend(req):
        """Restart backend: the backend restarts itself; this app stays up and finds it again.
        `drop_queue: true` stops the running and waiting jobs first; without it a busy backend refuses and says `busy`."""
        session = backend.session
        if session is None:
            return web.json_response({"detail": NO_BACKEND}, status=409)
        try:
            body = await req.json()
        except ValueError:
            body = {}
        drop = isinstance(body, dict) and body.get("drop_queue") is True
        mode = "clean" if isinstance(body, dict) and body.get("mode") == "clean" else "keep"
        try:
            await off(lambda: session.conn._json("POST", "/api/restart", {"mode": mode, "drop_queue": drop, **({"done_with": backend.done_with()} if mode == "clean" else {})}, ok=(200, 202)))
        except Exception as exc:  # noqa: BLE001  the backend's own sentence is the answer
            busy = any(said in str(exc) for said in ("running or waiting", "training is going on", "did not answer"))          # a worker that does not answer can be forced too
            return web.json_response({"detail": str(exc), "busy": busy}, status=409)
        return web.json_response({"restarting": True, "restarted": True})

    @table.get(P + "/api/backend/storage")
    async def _storage(_req):
        """The room the results and uploads kept on the backend take."""
        session = backend.session
        if session is None:
            return web.json_response({"detail": NO_BACKEND}, status=409)
        try:
            return web.json_response(await off(lambda: session.conn._json("GET", "/api/storage")))
        except Exception as exc:  # noqa: BLE001
            return web.json_response({"detail": str(exc)}, status=getattr(exc, "status", 0) or 502)

    @table.post(P + "/api/backend/storage/clean")
    async def _storage_clean(_req):
        """Delete them. Not while a run or a clip tool still needs what is there, a result on its way to this computer included."""
        session = backend.session
        if session is None:
            return web.json_response({"detail": NO_BACKEND}, status=409)
        if clip_tools.TOOL_JOBS or await off(runs.working):
            return web.json_response({"detail": "The backend is working, or a result is still on its way here. Clean when it has finished."}, status=409)
        try:
            return web.json_response(await off(lambda: session.conn._json("POST", "/api/storage/clean", {})))
        except Exception as exc:  # noqa: BLE001
            return web.json_response({"detail": str(exc)}, status=getattr(exc, "status", 0) or 502)

    @table.get(P + "/api/encoder-fix")
    async def _encoder_fix_state(_req):
        try:
            return web.json_response(await off(lambda: session_json(backend, "/api/encoder-fix")))
        except Exception as exc:  # noqa: BLE001
            return web.json_response({"detail": str(exc)}, status=502)

    @table.post(P + "/api/encoder-fix")
    async def _encoder_fix_start(req):
        session = backend.session
        if session is None:
            return web.json_response({"detail": NO_BACKEND}, status=409)
        try:
            body = await req.json()
            return web.json_response(await off(lambda: session.conn._json("POST", "/api/encoder-fix", body)))
        except Exception as exc:  # noqa: BLE001
            return web.json_response({"detail": str(exc)}, status=getattr(exc, "status", 0) or 502)

    @table.get(P + "/api/addons")
    async def _addons_get(_req):
        session = backend.session
        if session is None:
            return web.json_response({"addons": []})
        try:
            return web.json_response(await off(lambda: session.conn._json("GET", "/api/addons")))
        except Exception as exc:  # noqa: BLE001
            if getattr(exc, "status", None) == 404:               # an older backend has none
                return web.json_response({"addons": []})
            return web.json_response({"detail": f"The backend did not answer the add-on list: {exc}"}, status=502)

    @table.post(P + "/api/addons")
    async def _addons_set(req):
        session = backend.session
        if session is None:
            return web.json_response({"detail": NO_BACKEND}, status=409)
        try:
            body = await req.json()
            return web.json_response(await off(lambda: session.conn._json("POST", "/api/addons", body)))
        except Exception as exc:  # noqa: BLE001
            return web.json_response({"detail": str(exc)}, status=getattr(exc, "status", 0) or 502)

    @table.get(P + "/api/log")
    async def _log(req):
        """The Log window: the backend's own log file, asked of the backend (so also on a rental), or with `of=app` what this app itself said
        (projects, media, training sets, the tunnel), which needs no backend."""
        if req.query.get("of") == "app":
            return web.json_response(_own_log())
        session = backend.session
        if session is None:
            return web.json_response({"lines": [], "tones": [], "path": None, "detail": NO_BACKEND, "no_backend": True})
        try:
            limit = int(req.query.get("limit", 600) or 600)
        except ValueError:
            limit = 600
        query = "?limit=%d%s" % (limit, "&previous=1" if req.query.get("previous") == "1" else "")
        try:
            return web.json_response(await off(lambda: session.conn._json("GET", "/api/log" + query)))
        except Exception as exc:  # noqa: BLE001  the reason is the answer
            old = getattr(exc, "status", 0) == 404
            why = "This backend is older than the app and has no log to give yet: update it (Settings > Updates)." if old else f"The backend did not give its log: {exc}"
            return web.json_response({"lines": [], "tones": [], "path": None, "detail": why})

    @table.get(P + "/api/system")
    async def _system(_req):
        """About: the machine the BACKEND runs on, asked of it (this computer only when the backend is here)."""
        session = backend.session
        if session is None:
            return web.json_response({"error": NO_BACKEND}, status=409)
        try:
            return web.json_response(await off(lambda: session.conn._json("GET", "/api/system")))
        except Exception as exc:  # noqa: BLE001  the reason is the answer
            return web.json_response({"error": str(exc)}, status=502)

    @table.get(P + "/api/stats")
    async def _stats(_req):
        """The menubar's live chip: what the machine the BACKEND runs on is doing now, asked of it."""
        session = backend.session
        if session is None or session.conn is None:
            return web.json_response({"error": NO_BACKEND}, status=409)
        try:
            return web.json_response(await off(lambda: session.conn._json("GET", "/api/stats", timeout=5)))
        except Exception as exc:  # noqa: BLE001  the chip hides itself when it gets no answer
            return web.json_response({"error": str(exc)}, status=502)

    @table.get(P + "/api/readiness")
    async def _readiness(_req):
        """Ready to generate?: plain checks, asked of the connected backend."""
        def row(level, text):
            return {"level": level, "text": text}
        if backend.session is None:
            return web.json_response({"rows": [row("warn", NO_BACKEND)]})
        if _req.query.get("encoding") == "1":           # what saving a video needs, on the backend alone
            try:
                return web.json_response(await off(lambda: session_json(backend, "/api/readiness?encoding=1")))
            except Exception as exc:  # noqa: BLE001
                return web.json_response({"rows": [dict(row("warn", f"The backend could not check its video encoding: {exc}"), area="video")]})
        if _req.query.get("speed") == "1":              # the card's own timing: the backend's rows alone
            try:
                return web.json_response(await off(lambda: session_json(backend, "/api/readiness?speed=1")))
            except Exception as exc:  # noqa: BLE001
                return web.json_response({"rows": [row("warn", f"The backend could not time its card: {exc}")]})
        caps = await off(_caps, backend)
        if not caps:
            why = backend.caps_error or "no answer"
            return web.json_response({"rows": [row("warn", f"The backend is connected but did not say what it can do: {why}")]})
        rows = [row("ok", f"Backend {backend.where} is connected ({caps.get('backend_version', '?')}).")]
        try:
            info = await off(lambda: session_json(backend, "/api/system"))
        except Exception:  # noqa: BLE001  the machine card is a courtesy
            info = {}
        gpus = info.get("gpus") or []
        rows.append(row("ok" if gpus else "warn", ("Graphics: " + ", ".join(str(g.get("name", g)) if isinstance(g, dict) else str(g) for g in gpus))
                        if gpus else "The backend has no graphics card (CPU only): generating will be very slow."))
        disk = (info.get("disk") or {}).get("free_gb")
        if disk is not None and disk < 20:
            rows.append(row("warn", f"Only {disk} GB of disk is free on the backend."))
        files = caps.get("models") or []
        if not files:
            rows.append(row("warn", "The backend found no model files. Put them in its FunUI/models folder (checkpoints, diffusion_models, text_encoders, vae, loras). New files appear by themselves."))
        else:
            rows.append(row("ok", f"{len(files)} model files found."))
        for family, decl in sorted(stations.families(caps).items()):
            gone = [part for part in decl.components if part not in decl.optional and not stations._files_for(part, caps, decl)]
            rows.append(row("ok" if not gone else "warn", f"{decl.title}: " + ("all its files are there." if not gone else
                            "missing " + ", ".join(p.replace("_", " ") for p in gone) + " (files are recognised by their contents, not their folder).")))
        for module_id, why in sorted((caps.get("modules_unavailable") or {}).items()):
            if module_id not in stations.HIDDEN_MODIFIERS:
                title = (stations.catalog.module_decls().get(module_id) or {}).get("title", module_id)
                rows.append(row("warn", f"{title} is not offered on this backend: {why}"))
        try:                                   # the backend runs its own checks (encoders, packages, add-ons); an older one has none
            rows += (await off(lambda: session_json(backend, "/api/readiness"))).get("rows") or []
        except Exception:  # noqa: BLE001
            rows.append(row("warn", "This backend is older than the app and cannot run the machine checks: update it (Settings > Updates)."))
        return web.json_response({"rows": rows})

    @table.get(P + "/api/nodes")
    async def _nodes(req):
        caps = await off(_editor_caps, backend, req.query.get("fresh") == "1")
        family = req.query.get("family") or (stations.default_family(caps) if caps else None)
        wanted = [n.strip() for n in (req.query.get("classes") or "").split(",") if n.strip()][:200]
        return web.json_response({"nodes": {n: stations.describe(n, caps, family) for n in wanted}})

    @table.post(P + "/api/run")
    async def _run(req):
        try:
            body = await req.json()
            manifest = body["manifest"]
        except (ValueError, KeyError, TypeError):
            return web.json_response({"error": "A run sends its frozen request as `manifest`."}, status=400)
        try:
            job_id = await off(lambda: runs.submit(manifest, str(body.get("client_id") or ""), body.get("extra")))
        except (ValueError, TypeError, AttributeError) as exc:
            return web.json_response({"error": str(exc) or "The run request is not in the form FunUI expects."}, status=400)
        except RuntimeError as exc:
            return web.json_response({"error": str(exc)}, status=503)
        except OSError as exc:
            return web.json_response({"error": f"The backend could not be reached: {exc}"}, status=503)
        return web.json_response({"id": job_id})

    @table.get(P + "/api/run/queue")
    async def _run_queue(_req):
        return web.json_response(runs.queue())

    @table.post(P + "/api/run/left")
    async def _run_left(req):
        """A page that has just opened asks for a run whose own page was closed: {client: its id} -> the run, or {}."""
        body = await req.json()
        client = str(body.get("client") or "") if isinstance(body, dict) else ""
        return web.json_response((runs.left(client, set(sockets.values()) - {""}) if client else None) or {})

    @table.get(P + "/api/run/events")
    async def _run_events(req):
        ws = web.WebSocketResponse(heartbeat=25.0)
        await ws.prepare(req)
        loop_box["loop"] = asyncio.get_running_loop()
        sockets[ws] = str(req.query.get("clientId") or "")
        try:
            async for _msg in ws:
                pass
        finally:
            sockets.pop(ws, None)
        return ws

    @table.get(P + "/api/run/file/{name}")
    async def _run_file(req):
        path = runs.file(req.match_info["name"])
        if path is None:
            return web.json_response({"error": "No such result on this computer."}, status=404)
        return web.FileResponse(path, headers={"Cache-Control": "private, max-age=31536000, immutable"})

    @table.get(P + "/api/run/{id}")
    async def _run_get(req):
        got = runs.get(req.match_info["id"])
        if got is None:
            return web.json_response({"error": "No such run."}, status=404)
        return web.json_response(got)

    @table.post(P + "/api/run/{id}/told")
    async def _run_told(req):
        """A page has the end of this run."""
        runs.told(req.match_info["id"])
        return web.json_response({})

    @table.post(P + "/api/run/{id}/cancel")
    async def _run_cancel(req):
        return web.json_response({"cancelled": await off(runs.cancel, req.match_info["id"], req.query.get("hard") == "1")})

    @table.get(P + "/api/health")
    async def _health(_req):
        """Names this app's run and the connected backend's run: an open page that sees either start again reloads itself.
        `where` is the backend's address, so another backend is told apart from the same one started again."""
        session = backend.session
        theirs, maintenance, addon_restart = "", None, False
        if session is not None and session.conn is not None:
            try:
                said = await asyncio.wait_for(probe(session.conn.health), 3)
                theirs = str(said.get("boot") or "")
                maintenance = said.get("maintenance") if isinstance(said.get("maintenance"), dict) else None
                addon_restart = bool(said.get("addon_restart"))
            except Exception:  # noqa: BLE001  restarting or busy: no name now
                theirs = ""
        return web.json_response({"ok": True, "boot": BOOT, "backend": theirs, "where": backend.where if theirs else "", "maintenance": maintenance,
                                  "addon_restart": addon_restart})

    @table.get(P + "/api/backend")
    async def _status(_req):
        session = backend.session
        if session is not None and session.conn is not None and "known" not in _req.query:          # `known`: only what is known already, without asking the backend
            busy = await off(runs.working)
            try:
                await asyncio.wait_for(probe(session.conn.health), BUSY_WAIT if busy else 10)
                backend.misses = 0
            except Exception as exc:  # noqa: BLE001  any failure means the same thing here: it did not answer
                restarting = session.mode != "local" and find.STARTING in str(exc)          # its control process says it is on its way up: not silent
                backend.misses += 0 if restarting else 1                      # a busy backend or a slow line misses a check now and then
                cut = _is_cut(session, exc)
                if backend.session is session and backend.misses >= (BUSY_MISSES if busy and not cut else MISSES):
                    backend.misses = 0
                    if not await off(backend.lose, session):
                        asyncio.get_running_loop().run_in_executor(searches, backend.search)
        asyncio.get_running_loop().run_in_executor(None, media.forget_unused_sounds)
        return web.json_response(await off(backend.public))

    @table.post(P + "/api/backend")
    async def _connect(req):
        try:
            body = await req.json()
            if not isinstance(body, dict):
                raise ValueError("The connection request is not in the form FunUI expects.")
            if isinstance(body, dict) and body.get("reconnect"):
                remote = backend.memory.get().get("last_remote")
                if not isinstance(remote, dict):
                    raise ValueError("There is no earlier connection to repeat.")
            else:
                remote = _remote_from(body)
            attempt = {"cancelled": False}
            backend.attempt = attempt
            loop = asyncio.get_running_loop()
            work = loop.run_in_executor(None, backend.connect, remote, body.get("trust"), attempt)
            gone = loop.create_future()
            attempt["gone"] = lambda: loop.call_soon_threadsafe(lambda: gone.done() or gone.set_result(True))
            await asyncio.wait({work, gone}, return_when=asyncio.FIRST_COMPLETED)
            if attempt["cancelled"]:
                work.add_done_callback(lambda f: f.exception())          # a late failure of the abandoned try is nobody's news
                return web.json_response({"error": "Connecting was cancelled.", "cancelled": True}, status=409)
            await work
        except find.NewHost as exc:
            return web.json_response({"error": str(exc), "fingerprints": [
                {"kind": k.kind, "fingerprint": k.fingerprint} for k in exc.keys]}, status=409)
        except (ValueError, TypeError, RuntimeError, OSError) as exc:
            return web.json_response({"error": _plain_failure(exc)}, status=400)
        return web.json_response(await off(backend.public))

    @table.post(P + "/api/backend/lost")
    async def _lost(req):
        """What to do about a remote backend that went silent: {"do": "cancel" | "again" | "here"}."""
        try:
            body = await req.json()
        except ValueError:
            body = None
        do = body.get("do") if isinstance(body, dict) else None
        if do == "here":
            await asyncio.get_running_loop().run_in_executor(searches, backend.switch_here)
        elif do in ("cancel", "again"):
            await off(backend.let_go if do == "cancel" else backend.try_again)
        else:
            return web.json_response({"error": "Say what to do: cancel, again or here."}, status=400)
        return web.json_response(await off(backend.public))

    @table.post(P + "/api/backend/connect/cancel")
    async def _connect_cancel(_req):
        """The Cancel button of a connection that is still opening: the try is let go, and a session it opens late is closed."""
        attempt = getattr(backend, "attempt", None)
        with backend.lock:
            if not attempt or attempt.get("cancelled") or attempt.get("done"):     # nothing opening, or it has just connected
                return web.json_response({"cancelled": False})
            attempt["cancelled"] = True
        attempt["gone"]()
        return web.json_response({"cancelled": True})

    @table.delete(P + "/api/backend")
    async def _disconnect(_req):
        await asyncio.get_running_loop().run_in_executor(None, backend.disconnect)
        return web.json_response(await off(backend.public))

    @table.post(P + "/api/backend/forget")
    async def _forget(_req):
        await asyncio.get_running_loop().run_in_executor(None, backend.forget)
        return web.json_response(await off(backend.public))

    @table.get(P + "/api/media/sync")
    async def _media_sync(_req):
        return web.json_response(await off(backend.media_where))

    @table.post(P + "/api/media/sync/run")
    async def _media_sync_run(_req):
        return web.json_response(await off(backend.media_sync_run))

    @table.post(P + "/api/backend/search")
    async def _search(_req):
        await asyncio.get_running_loop().run_in_executor(searches, backend.search)
        return web.json_response(await off(backend.public))

    # Render (the monitor, poster, last frame, export) works on this computer alone, without a backend.
    render = web.RouteTableDef()
    try:
        from modules.output.render import routes as render_routes
        render_routes(render, P + "/api/m/render", web)
    except Exception as exc:  # noqa: BLE001  the rest of the app works without it
        print(f"[Log] Warning: the preview and clip tools did not load -- {type(exc).__name__}: {exc}", flush=True)
    modcalls = web.RouteTableDef()

    @table.get(P + "/api/modules")
    async def _modules(_req):
        """Which feature modules this app has: the ones the connected backend offers (under the names the screens know them by)
        and the preview tools this client serves itself. A screen whose module is absent stays hidden.
        ?names=1 answers only {"modules": [ids]}, from this app alone: the page needs them to start and never waits for a backend."""
        if _req.query.get("names") == "1":
            known = await off(lambda: stations.ui_manifest(_own_caps(), local=LOCAL_SCREENS))
            return web.json_response({"modules": [m["id"] for m in known["modules"]]})
        caps = await asyncio.get_running_loop().run_in_executor(probes, lambda: _editor_caps(backend, fresh=_req.query.get("fresh") == "1"))
        return web.json_response(stations.ui_manifest(caps, local=LOCAL_SCREENS))

    @table.post(P + "/api/control/release")
    async def _release(req):
        """Turn a module back on after it failed a run: {"id": "<module id>"}."""
        from core import control
        try:
            body = await req.json()
        except ValueError:
            body = None
        shown = body.get("id") if isinstance(body, dict) else None
        if not isinstance(shown, str):
            return web.json_response({"detail": "Name a module."}, status=400)
        mid = next((k for k, v in stations.UI_IDS.items() if v == shown), shown)
        if not control.release(mid):
            return web.json_response({"detail": "The module could not be turned back on: the folder where FunUI keeps its state cannot be written."}, status=500)
        return web.json_response({"released": True})

    @modcalls.route("*", P + "/api/m/{module}/{tail:.*}")
    async def _module_call(req):
        """A feature module's own screen calls (block map, enhancer chat, ...) are answered by the module on the backend."""
        session = backend.session
        if session is None or session.conn is None:
            return web.json_response({"error": NO_BACKEND}, status=409)
        path = f"/api/m/{req.match_info['module']}/{req.match_info['tail']}"
        if req.query_string:
            path += "?" + req.query_string
        body = await req.read() if req.can_read_body else None
        head = {"Content-Type": req.content_type} if body else None
        if req.match_info["tail"] in STREAMED:
            return await _stream_through(req, session.conn, path, body, head)
        try:
            status, headers, data = await off(lambda: session.conn._request(req.method, path, body or None, head, timeout=300))
        except Exception as exc:  # noqa: BLE001
            return web.json_response({"error": str(exc)}, status=502)
        keep = {k: v for k, v in headers.items() if k.lower() in ("content-type", "content-disposition")}
        return web.Response(status=status, body=data, headers=keep)

    app.add_routes(table)                   # first, so these win over any v5 route of the same name
    app.add_routes(render)
    app.add_routes(modcalls)
    v5 = web.RouteTableDef()
    core_routes.register(v5)
    app.add_routes(v5)

    async def _watch():
        # While none is connected, keep looking on this computer, so a backend started later is picked up on its own.
        while True:
            await asyncio.sleep(5)
            if backend.session is None and backend.phase not in ("searching", "reconnecting") and not backend.stopped:
                await off(backend.look_here)

    async def _start(_app):
        loop_box["loop"] = asyncio.get_running_loop()
        asyncio.get_running_loop().run_in_executor(searches, backend.search)
        loop_box["watch"] = asyncio.ensure_future(_watch())

    async def _stop(_app):
        if loop_box.get("watch"):
            loop_box["watch"].cancel()
        runs.close()
        backend.close()

    app.on_startup.append(_start)
    app.on_cleanup.append(_stop)
    return app


async def _open_door(runner: web.AppRunner, state: Path, port: int, name: str) -> None:
    """The https way in for other machines, on the first of its ports that is free, and the links for it."""
    from shared import door
    try:
        tls, _pem, _print = await asyncio.to_thread(door.tls, state)
    except ImportError:
        print("Other machines cannot open FunUI: the Python package cryptography is missing. Run the installer again, or: pip install cryptography", flush=True)
        return
    ways = await asyncio.to_thread(door.ways_in, port, name)
    for here, reached in ways:
        try:
            await web.TCPSite(runner, "0.0.0.0", here, ssl_context=tls).start()
        except OSError:
            continue
        key = door.shown(access.load_key(state), state)
        door.tell([(f"https://{public}{P}/?key={key}", note) for public, note in reached],
                  "The browser warns about the certificate the first time, because FunUI made it itself: choose to go on. "
                  "Anyone who has the link can use this FunUI, so keep it to yourself.")
        return
    print(f"Other machines cannot open FunUI: port {', '.join(str(here) for here, _ in ways)} is in use. Name another one: --remote PORT", flush=True)


async def _run(app: web.Application, port: int, state: Path, remote: Optional[int], name: str) -> None:
    runner = web.AppRunner(app, handle_signals=True, shutdown_timeout=1.0)      # a page still open (its event stream) must not hold the quit
    await runner.setup()
    try:
        await web.TCPSite(runner, "127.0.0.1", port).start()
        if remote is not None:
            await _open_door(runner, state, remote, name)
        await asyncio.Event().wait()
    finally:
        await runner.cleanup()


def serve(port: int, state: Path, install_file: Path, open_browser: bool = True, remote: Optional[int] = None, name: str = "") -> None:
    """`remote`: a port (0: pick one) when other machines may open the app over https. `name`: the public address for the link; without
    `remote` it is a tunnel or gateway that brings https itself and passes on to this port."""
    import socket
    with socket.socket() as probe:
        if os.name != "nt":
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind(("127.0.0.1", port))
        except OSError:
            raise SystemExit(f"Port {port} is in use. FunUI may be open already: http://127.0.0.1:{port}{P}/ . Close it first, or start this one on another port (--port).") from None
    backend = Backend(state, install_file)
    key = access.load_key(state) if remote is not None or name else ""
    app = build_app(backend, key=key)
    if open_browser:
        import webbrowser

        async def _open(_app):
            asyncio.get_running_loop().call_later(0.5, webbrowser.open, f"http://127.0.0.1:{port}{P}/")
        app.on_startup.append(_open)
    print(f"FunUI is open at http://127.0.0.1:{port}{P}/", flush=True)
    if name and remote is None:
        from shared import door
        door.tell([(f"https://{name}{P}/?key={door.shown(key, state)}", "")], "Anyone who has the link can use this FunUI, so keep it to yourself.")
    from core.leaving import hang_up_is_stop
    hang_up_is_stop()
    # Not asyncio.run: it would hold the quit until every call to a slow backend has ended.
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    main = loop.create_task(_run(app, port, state, remote, name))
    try:
        loop.run_until_complete(main)
    except (KeyboardInterrupt, web.GracefulExit):
        pass
    finally:
        for left in ([main], asyncio.all_tasks(loop)):              # first the app closes in order, then what it left behind
            for task in left:
                task.cancel()
            loop.run_until_complete(asyncio.gather(*left, return_exceptions=True))
        loop.close()
