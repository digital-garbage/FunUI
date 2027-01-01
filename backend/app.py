"""The server's HTTP API. All JSON except media; progress travels on one websocket.

Built to pass a tunnel unchanged (SSH, or a Cloudflare tunnel on a rented box):
plain HTTP(S), standard headers, uploads in chunks well under 100 MB that resume,
and no request held open while a job runs.

Access: a request from this machine needs no key (FunUI on the same computer, or
through an SSH tunnel, which is protected by SSH). Anything else needs the
server's key: a request that arrives through a proxy counts as "anything else"
even when the proxy runs on this machine, so a Cloudflare tunnel never opens the
server without the key. The key reaches a browser once, through the printed link,
and then lives in a cookie.
"""

import asyncio
import hmac
import os
import ipaddress
import json
import secrets
from pathlib import Path
from typing import Optional, Set

from aiohttp import WSMsgType, web

from shared import answers, manifest as manifest_mod

from . import attention, attention_install
from .assets import MAX_CHUNK, AssetError
from .jobs import Paused, Queue
from .modules import UNAVAILABLE
from .pipnote import PipNote

from shared import access
from shared.access import COOKIE, LOCAL_NAMES, PROXY_HEADERS, _loopback, is_local, load_key  # noqa: F401


def _started_commit() -> str:
    try:
        from core import update as u
        return u._current_commit()
    except Exception:  # noqa: BLE001
        return ""


STARTED_COMMIT = _started_commit()          # the commit this process was loaded from (the folder may have moved since)


_CODE_STATE = {"at": 0.0, "value": {}}


def code_state() -> dict:
    """The last known `_code_state`, at once. It is refreshed in the background (git is slow on a busy machine), so the health check
    never waits for it, nor for a free worker thread."""
    import threading
    import time
    now = time.monotonic()
    if now - _CODE_STATE["at"] > 5.0 and not _CODE_STATE.get("busy"):
        _CODE_STATE["busy"] = True

        def refresh():
            try:
                _CODE_STATE["value"] = _code_state()
            finally:
                _CODE_STATE["at"], _CODE_STATE["busy"] = time.monotonic(), False
        if _CODE_STATE["at"] == 0.0:
            refresh()                                         # the first answer is real
        else:
            threading.Thread(target=refresh, daemon=True, name="funui-code-state").start()
    return _CODE_STATE["value"]


def _code_state() -> dict:
    """Where this server's code is: {repo, branch, commit, running, dirty}, or {} without git. `running` is the commit
    this process started on: it differs from `commit` when the folder was updated but the server not restarted."""
    try:
        from core import update as u
        return {"repo": str(u.REPO_ROOT), "branch": u._current_branch(), "commit": u._current_commit(),
                "running": STARTED_COMMIT, "dirty": u._is_dirty(untracked=False)}
    except Exception:  # noqa: BLE001 -- no git, not a checkout: the answer is just shorter
        return {}


from .codemove import move_code  # noqa: F401


class Server:
    def __init__(self, queue: Queue, runner, assets, library, state: Path, backend_version: str,
                 always_key: bool = False, restart_fn=None):
        self.queue, self.runner, self.assets, self.library = queue, runner, assets, library
        self.key = load_key(state)
        self.backend_version = backend_version
        self.always_key = always_key
        self.attention_installs = {}
        self.installing = set()               # add-ons being installed now
        self.addons_pending_restart = set()   # installed by pip, but this process may not see them yet
        self._pip_lock = __import__("threading").Lock()     # pip runs one install at a time: two at once change the same packages under each other
        self.maint = {"phase": "idle", "what": [], "detail": "", "since": 0.0, "error": "", "errors": [], "current": "", "finished": [], "progress": {}}       # what the pages show while an install or restart blocks the queue
        self._maint_msg = ""                  # the refusal text this install set on the queue (cleared only if it is still the one set)
        self.boot = __import__("uuid").uuid4().hex     # names this run of the process: a page that sees it change knows the server restarted
        self.addon_restart = False            # an add-on changed: a restart makes it count
        self.changing = ""                    # what is changing this backend's packages or code right now: the start of a sentence
        self.restart_scheduled = False         # closes the install window before the delayed process restart
        self.restart_fn = restart_fn          # replaces this process with a fresh one; set by __main__
        self.sockets: Set[web.WebSocketResponse] = set()
        self.loop: Optional[asyncio.AbstractEventLoop] = None
        queue.listeners.append(self._from_worker)
        from .clip_tools import Tools
        self.tools = Tools(assets, library, assets.temp / "tools", runner.device, runner)
        from .training.trainer import Trainer
        self.trainer = Trainer(runner, assets, library, state)
        self.trainer.closed = lambda: self.queue.paused

    # --- access ---------------------------------------------------------------------------------

    def _key_ok(self, request: web.Request) -> bool:
        given = request.cookies.get(COOKIE) or ""
        auth = request.headers.get("Authorization", "")
        if auth.startswith("Bearer "):
            given = auth[7:].strip()
        return bool(given) and hmac.compare_digest(given.encode(), self.key.encode())

    def allowed(self, request: web.Request) -> bool:
        if not self.always_key and is_local(request):
            return True
        return self._key_ok(request)

    @web.middleware
    async def guard(self, request: web.Request, handler):
        if access.other_site(request):               # browsers do not apply their cross-site rules to websockets, so every method is checked
            return web.json_response({"error": "Requests from other sites are refused."}, status=403)
        if request.path.startswith("/fun"):
            key = request.query.get("key")
            if key is not None and not self.always_key and is_local(request):
                raise web.HTTPFound("/fun/")                 # an old link on this machine: no key needed here
            if key is not None:
                if hmac.compare_digest(key.encode(), self.key.encode()):
                    resp = web.HTTPFound("/fun/")
                    resp.set_cookie(COOKIE, self.key, max_age=400 * 24 * 3600, httponly=True, samesite="Strict",
                                    secure=request.secure or request.headers.get("X-Forwarded-Proto") == "https")
                    raise resp
                return web.Response(text=NEED_LINK, content_type="text/html", status=403)
            if not self.allowed(request):
                return web.Response(text=NEED_LINK, content_type="text/html", status=403)
            return await handler(request)
        if not self.allowed(request):
            return web.json_response({"error": "This server needs its key. Open the link the server printed."}, status=401)
        return await handler(request)

    # --- events ---------------------------------------------------------------------------------

    def _from_worker(self, event: dict) -> None:
        if self.loop is not None:
            self.loop.call_soon_threadsafe(self._broadcast, event)

    def _broadcast(self, event: dict) -> None:
        text = json.dumps(event)
        for ws in list(self.sockets):
            if ws.closed:
                self.sockets.discard(ws)
                continue
            if ws._writer is not None and getattr(ws._writer.transport, "get_write_buffer_size", lambda: 0)() > (8 << 20):
                asyncio.ensure_future(ws.close())            # a client that stopped reading is dropped, not fed forever
                self.sockets.discard(ws)
                continue
            task = asyncio.ensure_future(ws.send_str(text))
            task.add_done_callback(lambda t, w=ws: (t.exception() is not None and self.sockets.discard(w)))

    async def events(self, request: web.Request):
        ws = web.WebSocketResponse(heartbeat=25.0)     # well inside the idle cut of common tunnels
        await ws.prepare(request)
        self.sockets.add(ws)
        await ws.send_str(json.dumps({"type": "hello", "queue": self.queue.listing()}))
        try:
            async for msg in ws:
                if msg.type == WSMsgType.ERROR:
                    break
        finally:
            self.sockets.discard(ws)
        return ws

    # --- endpoints ------------------------------------------------------------------------------

    async def health(self, request):
        import platform
        import torch
        return web.json_response({"boot": self.boot, "backend_version": self.backend_version, "platform": platform.platform(),
                                  "python": platform.python_version(), "torch": torch.__version__,
                                  "device": str(self.runner.device), "busy": self._at_work(),
                                  "maintenance": dict(self.maint),
                                  "addon_restart": self.addon_restart, "held": self._cannot_leave(),
                                  "code": code_state()})

    async def capabilities(self, request):
        return web.json_response({
            "backend_version": self.backend_version,
            "families": {f: d.to_public() for f, (d, _pkg) in self.runner.families.items()},
            "modules": sorted(self.runner.modules),
            "module_decls": {m: d.to_public() for m, (d, _pkg) in sorted(self.runner.modules.items())},
            "no_card": self.runner.device.type != "cuda",
            "modules_unavailable": dict(sorted(UNAVAILABLE.items())),
            "providers": {"attention": [name for name in attention.available(self.runner.device)
                                         if self.attention_installs.get(f"attention_{name}", {}).get("state") not in ("failed", "restart_required")], "engine": ["native"], "precision": ["bf16", "fp16", "fp32"],
                          "weights": self._weight_formats()},
            "models": self._models_now(),
            "training": {f: {"title": m["title"], "step": m["step"], "algorithms": m["algorithms"]} for f, m in self.trainer.info()["families"].items()},
        })

    def _weight_formats(self) -> list:
        """"stored" and every weight format a loaded model family declares (the order of the declarations), so a new family's formats need no edit here."""
        out = ["stored"]
        for decl, _pkg in self.runner.families.values():
            out += [w for w in decl.weights if w not in out]
        return out

    def _models_now(self) -> list:
        """The model files as the folders hold them now (a file put there after the start is listed, and hashed in the background)."""
        if self.library.refresh():
            import threading
            if not any(t.name == "funui-hash-refresh" for t in threading.enumerate()):
                threading.Thread(target=self.library.hash_all, daemon=True, name="funui-hash-refresh").start()
        return self.library.listing()

    # --- add-ons: optional packages a feature needs, installed from the app -------------------------------------

    def addons_view(self) -> list:
        from core import addons
        out = addons.listing()
        for a in out:
            a["installing"] = a["id"] in self.installing
            if a["installing"]:
                a["state"] = "pending"
            elif a["state"] == "pending" and a["id"] in self.addons_pending_restart:
                a["state"] = "restart_required"
        if attention_install.offered(self.runner.device):
            available = attention.available(self.runner.device)
            for aid, title in attention_install.TITLES.items():
                state = self.attention_installs.get(aid, {})
                status = ("pending" if aid in self.installing else state.get("state") or
                          ("installed" if aid.removeprefix("attention_") in available else "available"))
                out.append({"id": aid, "title": title, "kind": "attention", "state": status,
                            "installing": status == "pending", "failed": state.get("failed"),
                            "wheel_check": state.get("wheel_check")})
        return out

    async def addons_get(self, request):
        return web.json_response({"addons": await asyncio.to_thread(self.addons_view), "restart_needed": self.addon_restart})

    async def addons_set(self, request):
        """{"id", "enabled"}: switching one on installs it now, in the background, and the server restarts once it is in
        (when nothing runs); the page watches the listing."""
        from core import addons
        try:
            body = await request.json()
        except ValueError:
            body = None
        aid = body.get("id") if isinstance(body, dict) else None
        on = body.get("enabled") if isinstance(body, dict) else None
        if not isinstance(aid, str) or not isinstance(on, bool):
            return web.json_response({"detail": "Say which add-on, and true or false."}, status=400)
        if self.restart_scheduled:
            return web.json_response({"detail": "The backend is restarting. Try changing add-ons when it is back."}, status=409)
        if aid in attention_install.TITLES:
            if not on or not attention_install.offered(self.runner.device):
                return web.json_response({"detail": "This backend cannot install that attention method."}, status=400)
            compile_source = body.get("compile_source") is True
            check = self.attention_installs.get(aid, {}).get("wheel_check")
            if compile_source and (not check or body.get("wheel_check") != check):
                return web.json_response({"detail": "Check for a precompiled wheel before requesting a source build."}, status=409)
            self._install_attention(aid, compile_source)
            return web.json_response({"addons": await asyncio.to_thread(self.addons_view), "restart_needed": self.addon_restart})
        known = addons._BY_ID.get(aid)
        if known is None or not known["offered"]():
            return web.json_response({"detail": f"This backend does not offer {aid} (the NVIDIA add-ons need an RTX card)."}, status=400)
        was_wanted = await asyncio.to_thread(lambda: aid in addons._wanted(addons._read()))
        if self.restart_scheduled:
            return web.json_response({"detail": "The backend is restarting. Try changing add-ons when it is back."}, status=409)
        if not await asyncio.to_thread(addons.set_wanted, aid, on):
            return web.json_response({"detail": "The choice could not be saved: the folder where FunUI keeps its state cannot be written."}, status=500)
        if self.restart_scheduled:
            await asyncio.to_thread(addons.set_wanted, aid, was_wanted)
            return web.json_response({"detail": "The backend is restarting. Try changing add-ons when it is back."}, status=409)
        if on:
            self._install_addon(aid)
        else:
            self.addons_pending_restart.discard(aid)
            self.addon_restart = True                 # a feature switched off leaves the next start
        return web.json_response({"addons": await asyncio.to_thread(self.addons_view), "restart_needed": self.addon_restart})

    def install_wanted_addons(self) -> list:
        """At start: every add-on that is switched on, offered here and not installed gets installed in the background (the server
        is already up, and restarts once when an install lands and nothing runs). A failed one is not tried again until it is
        switched on again. Returns the ids started."""
        from core import addons
        data = addons._read() or {}
        failed, wanted = data.get("failed") or {}, addons._wanted(data if data else None)
        todo = [a["id"] for a in addons.ADDONS if a["id"] in wanted and a["offered"]() and not addons._present(a) and a["id"] not in failed]
        for aid in todo:
            self._install_addon(aid)
        return todo

    def _maintenance(self, phase: str, detail: str = "", error: str = "") -> None:
        """What the pages show: idle, installing or failed. While an install is under way the queue
        refuses new jobs with the same words; after installs settle, generation resumes until the person chooses to restart."""
        import time
        from core import addons
        titles = {**{a["id"]: a["title"] for a in addons.ADDONS}, **attention_install.TITLES}
        what = sorted(titles[i] for i in self.installing if i in titles) or list(self.maint.get("what") or [])
        if phase != self.maint["phase"]:
            self.maint["since"] = time.time()
        self.maint.update(phase=phase, detail=detail, error=error, what=what if phase != "idle" else [])
        if phase != "installing":
            self.maint.update(current="", finished=[], progress={})
        names = ", ".join(what)
        if phase == "installing":
            text = f"Installing {names}. FunUI will ask before restarting when the install is finished."
            self._maint_msg = self.queue.paused = text
            self.maint["message"] = text
        else:
            self.maint.pop("message", None)
            if self._maint_msg and self.queue.paused == self._maint_msg:
                self.queue.paused = ""
            self._maint_msg = ""

    def _pip_line(self, title: str, note, text: str) -> None:
        """One line of pip's output: the plain line for the log tail, and the stage, file and speed for the install card."""
        import time
        if not text.startswith("Progress "):
            self.maint.update(detail=text[:200])
        if note.feed(text, time.time()):
            self.maint.update(current=title, progress=note.snapshot())

    def _install_attention(self, aid: str, allow_source: bool) -> None:
        import importlib
        import logging
        import threading

        name = aid.removeprefix("attention_")
        previous = self.attention_installs.get(aid, {}).get("state")
        if aid in self.installing or (previous != "failed" and name in attention.available(self.runner.device)):
            return
        if not self.installing:
            self.maint["errors"] = []
        self.installing.add(aid)
        self.attention_installs.pop(aid, None)
        self._maintenance("installing", "Checking for a precompiled attention wheel.")
        title = attention_install.TITLES[aid]
        logger = logging.getLogger(__name__)

        def work():
            note = PipNote()

            def line(text):
                if not text.startswith("Progress "):
                    logger.info("%s: %s", title, text)
                self._pip_line(title, note, text)

            try:
                with self._pip_lock:
                    status = attention_install.install(name, allow_source, line)
                    importlib.invalidate_caches()
                self.attention_installs[aid] = {"state": status}
                if status == "source_required":
                    self.attention_installs[aid]["wheel_check"] = secrets.token_urlsafe()
                if status == "installed":
                    self.attention_installs[aid]["state"] = "restart_required"
                    self.addon_restart = True
            except Exception as exc:  # noqa: BLE001 -- show pip and lookup failures in the Model panel
                logger.warning("%s install failed: %s", title, exc)
                self.attention_installs[aid] = {"state": "failed", "failed": str(exc)}
                self.maint.setdefault("errors", []).append(f"{title} could not be installed.")
            finally:
                self.installing.discard(aid)
                if not self.installing:
                    errors = self.maint.get("errors") or []
                    self._maintenance("failed" if errors else "idle", error="\n".join(errors))

        threading.Thread(target=work, daemon=True, name=f"funui-{aid}").start()

    def _install_addon(self, aid: str) -> None:
        import importlib
        import threading
        from core import addons, update
        a = addons._BY_ID[aid]
        if aid in self.installing or addons._present(a):
            self.addon_restart = True
            return
        if not self.installing:
            self.maint["errors"] = []
        self.installing.add(aid)
        self._maintenance("installing", "Starting the install.")
        import logging
        log = logging.getLogger(__name__)

        def work():
            note = PipNote()
            try:
                log.info("Installing the add-on %s (%s)...", a["title"], ", ".join(a["requires"]))
                with self._pip_lock:                      # the next one waits for this one, and finds what it brought already there
                    importlib.invalidate_caches()
                    result = ({"ran": False, "ok": True} if addons._present(a) else
                              update.install_lines(a["requires"], upgrade=tuple(a.get("floors") or ()), on_line=lambda t: self._pip_line(a["title"], note, t)))
                importlib.invalidate_caches()
                landed = addons._present(a) or bool(result.get("ran") and result.get("ok"))       # pip finished: the next process sees it, even if this one cannot yet
                if not landed:
                    log.warning("The add-on %s could not be installed: %s", a["title"], result.get("detail") or "the install did not finish")
                    reason = result.get("reason") or (str(result.get("detail") or "").strip().splitlines() or ["the install did not finish"])[0][:300]
                    failure = f"{a['title']} could not be installed: {reason}"
                    with addons._lock:
                        data = addons._read()
                        failed = dict((data or {}).get("failed") or {})
                        failed[aid] = reason
                        addons._write({"wanted": sorted(addons._wanted(data)), "failed": failed})
                    self.installing.discard(aid)
                    self.maint["errors"].append(failure)
                    if not self.installing:
                        self._maintenance("failed", error="\n".join(self.maint["errors"]))
                else:
                    log.info("The add-on %s is installed.", a["title"])
                    self.addons_pending_restart.add(aid)
                    self.addon_restart = True
                    self.installing.discard(aid)
                    self.maint["what"] = sorted(set(self.maint.get("what") or []) | {a["title"]})
                    self.maint["finished"] = sorted(set(self.maint.get("finished") or []) | {a["title"]})
                    if not self.installing:
                        errors = self.maint.get("errors") or []
                        self._maintenance("failed" if errors else "idle", error="\n".join(errors))
            except Exception as exc:  # noqa: BLE001 -- the reason is shown with the add-on
                import logging
                logging.getLogger(__name__).warning("add-on %s: %s", aid, exc)
                self.installing.discard(aid)
                self.maint["errors"].append(f"{a['title']} could not be installed: {exc}")
                if not self.installing:
                    self._maintenance("failed", error="\n".join(self.maint["errors"]))
            finally:
                self.installing.discard(aid)
        threading.Thread(target=work, daemon=True, name=f"funui-addon-{aid}").start()

    def _begin_swap(self) -> str:
        """Nothing starts while torch is being switched: the restart after it would end it. -> why the switch cannot be done now, or ""."""
        busy = self._busy_now()
        if busy["running"] or busy["waiting"]:
            return f"{self._what_runs(busy)}. Switch torch when that has finished."
        if self.installing:
            return "An add-on is still installing. Switch torch when it has finished."
        if self.restart_scheduled:
            return "The backend is already updating or restarting."
        self.restart_scheduled, self.changing = True, "Torch is being switched"
        self.queue.paused = "Torch is being switched on the backend, which restarts afterwards. Generate when it is back."
        return ""

    def _cannot_leave(self) -> str:
        """Why this process must not end now: pip is changing its Python packages, and half a change can leave a backend that does not start. Or ""."""
        if self.installing:
            return "An add-on is installing on the backend. Stopping it now would cut the install in half: wait for it to finish."
        if self.changing:
            return f"{self.changing} on the backend. Stopping it now would cut that in half: wait for it to finish."
        return ""

    def _finish_swap(self, restart: bool) -> None:
        import time
        self.changing = ""
        if not restart:
            self.restart_scheduled = False
            self.queue.paused = ""
            return
        while self.tools.busy():                          # an upscale or interpolation started meanwhile is let finish first
            time.sleep(1.0)
        self._do_restart()

    async def log(self, request):
        """The end of this backend's own log (`?previous=1`: the run before)."""
        from . import logfile
        try:
            limit = int(request.query.get("limit", 600))
        except ValueError:
            limit = 600
        return web.json_response(await asyncio.to_thread(logfile.recent, self.assets.root, limit, request.query.get("previous") == "1"))

    async def system(self, request):
        """The machine this backend runs on: its card, memory and disk (what About shows)."""
        from core import sysinfo
        return web.json_response(await asyncio.to_thread(sysinfo.collect))

    async def stats(self, request):
        """What the machine is doing right now (CPU, RAM against its limit, card load and memory), for the menubar's live chip."""
        from core import sysinfo
        return web.json_response(await asyncio.to_thread(sysinfo.live))

    async def readiness(self, request):
        """Real checks of this machine (ffmpeg and its encoders, torch and the GPU, packages, add-ons), run now."""
        from . import readiness
        if request.query.get("encoding") == "1":                 # only what saving a video needs: quick enough for the setup window
            return web.json_response({"rows": [dict(r, area="video") for r in await asyncio.to_thread(readiness.encoding_rows)]})
        return web.json_response({"rows": await asyncio.to_thread(readiness.collect, request.query.get("speed") == "1")})

    async def encoder_fix_state(self, request):
        from . import encoder_fix
        return web.json_response(encoder_fix.state())

    async def encoder_fix_start(self, request):
        """{"what"}: install what saving a video lacks (see backend.encoder_fix)."""
        from . import encoder_fix
        try:
            body = await request.json()
            return web.json_response(await asyncio.to_thread(encoder_fix.start, body.get("what")))
        except (ValueError, AttributeError, TypeError) as exc:
            return web.json_response({"error": str(exc)}, status=400)

    async def models_rescan(self, request):
        await asyncio.to_thread(self.library.scan)
        # Files added since the start are hashed too, in the background, so they become usable without a restart.
        import threading
        threading.Thread(target=self.library.hash_all, daemon=True, name="funui-hash-rescan").start()
        return web.json_response({"models": self.library.listing()})

    async def asset_head(self, request):
        sha = request.match_info["sha"]
        try:
            size = self.assets.size(sha)
            if size is not None:
                return web.Response(status=200, headers={"Content-Length": str(size)})
            return web.Response(status=404, headers={"Upload-Offset": str(self.assets.received(sha))})
        except AssetError:
            return web.Response(status=400)

    async def asset_get(self, request):
        sha = request.match_info["sha"]
        try:
            path = self.assets.path(sha)
        except AssetError as exc:
            return web.json_response({"error": str(exc)}, status=400)
        if not path.is_file():
            return web.json_response({"error": "No such asset."}, status=404)
        return web.FileResponse(path, headers={"Cache-Control": "private, max-age=31536000, immutable"})

    async def asset_put(self, request):
        sha = request.match_info["sha"]
        try:
            offset, total = int(request.query.get("offset", "0")), int(request.query["size"])
        except (KeyError, ValueError):
            return web.json_response({"error": "An upload names its offset and its full size."}, status=400)
        if request.content_length is not None and request.content_length > MAX_CHUNK:
            return web.json_response({"error": f"A chunk may hold at most {MAX_CHUNK // 2**20} MB."}, status=413)
        chunk = bytearray()
        async for block in request.content.iter_chunked(1 << 20):     # read() of a stream may stop early
            chunk += block
            if len(chunk) > MAX_CHUNK:
                return web.json_response({"error": f"A chunk may hold at most {MAX_CHUNK // 2**20} MB."}, status=413)
        chunk = bytes(chunk)
        try:
            have = await asyncio.to_thread(self.assets.write_chunk, sha, offset, chunk, total)
        except AssetError as exc:
            try:
                offset = self.assets.received(sha)
            except AssetError:
                return web.json_response({"error": str(exc)}, status=400)
            return web.json_response({"error": str(exc), "offset": offset}, status=409)
        except OSError as exc:
            return web.json_response({"error": f"The backend could not store the file: {exc.strerror or exc}."}, status=507)
        done = have >= total
        if done:
            self.queue.poke()
            self._broadcast({"type": "asset", "sha256": sha})
        return web.json_response({"offset": have, "done": done})

    async def jobs_post(self, request):
        try:
            manifest = await request.json()
        except (ValueError, RecursionError):
            return web.json_response({"error": "The job is not valid JSON."}, status=400)
        try:
            job = await asyncio.to_thread(self.queue.submit, manifest)
        except manifest_mod.ManifestError as exc:
            return web.json_response({"error": str(exc)}, status=422)
        except Paused as exc:
            return web.json_response({"error": str(exc)}, status=503)
        return web.json_response({"job": job.to_public(), "waiting_for": self.runner.missing_assets(manifest)},
                                 status=201)

    async def jobs_list(self, request):
        return web.json_response(self.queue.listing())

    async def job_get(self, request):
        job = self.queue.get(request.match_info["id"])
        if job is None:
            return web.json_response({"error": "No such job."}, status=404)
        return web.json_response(job.to_public(with_manifest=request.query.get("manifest") == "1"))

    async def job_delete(self, request):
        try:
            job = self.queue.cancel(request.match_info["id"], soft=request.query.get("soft") == "1")
        except KeyError:
            return web.json_response({"error": "No such job."}, status=404)
        return web.json_response(job.to_public())

    async def queue_patch(self, request):
        try:
            order = self.queue.reorder((await request.json()).get("order"))
        except (ValueError, AttributeError, TypeError) as exc:
            return web.json_response({"error": "The new order must list every waiting job exactly once."}, status=409)
        return web.json_response({"order": order})

    def _busy_now(self) -> dict:
        """Running and waiting counts. If they cannot be read, the answer is "busy" (never assume idle)."""
        try:
            counts = self.queue.counts()
            if not isinstance(counts.get("running"), int) or not isinstance(counts.get("waiting"), int):
                raise ValueError(counts)
            tools, training = self.tools.busy(), int(self.trainer.busy())          # not in the queue, but just as much running jobs
            return {**counts, "running": counts["running"] + tools + training, **({"training": True} if training else {})}
        except Exception:
            return {"running": 1, "waiting": 1, "unknown": True}

    def _at_work(self) -> bool:
        busy = self._busy_now()
        return bool(busy["running"] or busy["waiting"])

    @staticmethod
    def _what_runs(busy: dict) -> str:
        return "A LoRA training is going on" if busy.get("training") else "Jobs are running or waiting"

    async def _drop_work(self) -> bool:
        """Every job is cancelled. A training is paused, not lost: its state is kept, and it can be carried on after the restart."""
        dropped = await asyncio.to_thread(self.queue.drop_all)
        return await asyncio.to_thread(self.trainer.set_aside) and dropped

    async def storage(self, request):
        """The room the kept results and uploads take."""
        return web.json_response(await asyncio.to_thread(self.assets.usage))

    async def _let_go(self, body) -> dict:
        """Before a restart, an update or a stop: the results the app says it has (`done_with`) go from the store."""
        done = body.get("done_with") if isinstance(body, dict) else None
        if not isinstance(done, list) or not done:
            return {}
        return {"freed": (await asyncio.to_thread(self.assets.clean_store, done))["freed"]}

    async def storage_clean(self, request):
        """Empty the store, or only what `done_with` names; `mode` "clean" empties temp too. Refused while anything runs or waits: those runs read from it."""
        try:
            body = await request.json() if request.can_read_body else {}
        except ValueError:
            body = None
        only = body.get("done_with") if isinstance(body, dict) else None
        if body is None or only is not None and not isinstance(only, list):
            return web.json_response({"error": "Name the files to let go of, or nothing."}, status=400)
        if self.restart_scheduled or self.queue.paused:
            return web.json_response({"error": self.queue.paused or "The backend is restarting."}, status=409)
        self.queue.paused = "The backend's kept files are being deleted. Generate again in a moment."
        try:
            busy = self._busy_now()
            if busy["running"] or busy["waiting"]:
                return web.json_response({"error": "The backend is working. Clean when it has finished.", **busy}, status=409)
            if isinstance(body, dict) and body.get("mode") == "clean":
                await asyncio.to_thread(self.assets.clean_temp)
            return web.json_response(await asyncio.to_thread(self.assets.clean_store, only))
        finally:
            if not self.restart_scheduled:
                self.queue.paused = ""

    async def restart(self, request):
        """Restart and clean (empty temp) or Restart and keep. Refused while anything runs or waits,
        unless the person chose to drop the queue. Checked before anything is touched and again just before."""
        try:
            body = await request.json()
        except ValueError:
            body = None
        if not isinstance(body, dict) or body.get("mode") not in ("clean", "keep"):
            return web.json_response({"error": "Say whether to clean or keep."}, status=400)
        if self.restart_fn is None:
            return web.json_response({"error": "This server was not started in a way that can restart itself."}, status=409)
        if self.restart_scheduled:
            return web.json_response({"error": "The backend is already restarting."}, status=409)
        if self.installing:
            return web.json_response({"error": "An add-on is still installing. Wait for it to finish before restarting.",
                                      "installing": sorted(self.installing)}, status=409)
        drop = body.get("drop_queue") is True
        busy = self._busy_now()
        if (busy["running"] or busy["waiting"]) and not drop:
            return web.json_response({"error": f"{self._what_runs(busy)}. Wait until that has finished, or choose to stop it.",
                                      **busy}, status=409)
        self.restart_scheduled = True
        self.queue.paused = "The server is restarting. Send the job again in a moment."
        going = False
        try:
            if drop:
                stopped = await self._drop_work()
                if not stopped:                                       # a stuck run ignores Stop: leaving the process ends it
                    __import__("logging").getLogger(__name__).warning("A running job did not stop when asked: the server restarts anyway.")
            busy = self._busy_now()                                   # again, right before the restart
            if (busy["running"] or busy["waiting"]) and not drop:
                return web.json_response({"error": "A job arrived meanwhile, so the server did not restart.", **busy},
                                         status=409)
            if self.installing:
                return web.json_response({"error": "An add-on is still installing. Wait for it to finish before restarting.",
                                          "installing": sorted(self.installing)}, status=409)
            cleaned = await asyncio.to_thread(self.assets.clean_temp) if body["mode"] == "clean" else 0
            if self.installing:
                return web.json_response({"error": "An add-on started installing, so the backend did not restart.",
                                          "installing": sorted(self.installing)}, status=409)
            await self._let_go(body)
            going = True
        except Exception as exc:
            return web.json_response({"error": f"The restart stopped: {type(exc).__name__}: {exc}"}, status=500)
        finally:
            if not going:
                self.restart_scheduled = False
                self.queue.paused = ""                                # never left refusing jobs after a failed restart
        self._broadcast({"type": "restarting", "mode": body["mode"]})
        asyncio.get_running_loop().call_later(0.3, self._do_restart)
        return web.json_response({"restarting": True, "mode": body["mode"], "temp_files_removed": cleaned}, status=202)

    async def update(self, request):
        """Move this server's code to the client's: {branch, commit}. The branch is checked out and pulled, then the
        exact commit is taken when origin has it, requirements are installed, and the server restarts. Refused while
        anything runs or waits; checked before anything is touched and again right before the restart."""
        try:
            body = await request.json()
        except ValueError:
            body = None
        branch = str((body or {}).get("branch") or "").strip() if isinstance(body, dict) else ""
        commit = str((body or {}).get("commit") or "").strip() if isinstance(body, dict) else ""
        if not branch:
            return web.json_response({"error": "Say which branch."}, status=400)
        if commit and not all(ch in "0123456789abcdef" for ch in commit.lower()):
            return web.json_response({"error": "That is not a commit."}, status=400)
        if self.restart_fn is None:
            return web.json_response({"error": "This server was not started in a way that can restart itself."}, status=409)
        if self.restart_scheduled:
            return web.json_response({"error": "The backend is already updating or restarting."}, status=409)
        if self.installing:
            return web.json_response({"error": "An add-on is still installing. Wait for it to finish before updating.",
                                      "installing": sorted(self.installing)}, status=409)
        drop = isinstance(body, dict) and body.get("drop_queue") is True      # an update restarts like ComfyUI's: a running job is lost
        busy = self._busy_now()
        if (busy["running"] or busy["waiting"]) and not drop:
            return web.json_response({"error": f"{self._what_runs(busy)} on the server. Update it when that has finished.",
                                      **busy}, status=409)
        self.restart_scheduled, self.changing = True, "The new version is being installed"
        self.queue.paused = "The server is updating. Send the job again in a moment."
        going = False
        try:
            if drop and not await self._drop_work():
                __import__("logging").getLogger(__name__).warning("A running job did not stop when asked: the server updates and restarts anyway.")
            result = await asyncio.to_thread(move_code, branch, commit)
            if not result.get("moved"):
                return web.json_response({"restarting": False, **result})
            busy = self._busy_now()
            if (busy["running"] or busy["waiting"]) and not drop:
                return web.json_response({"error": "A job arrived meanwhile: the code moved, but the server did not "
                                                   "restart. Restart it when the job finishes.", **result, **busy}, status=409)
            if body.get("mode") == "clean":                           # "Update and clean", as "Restart and clean"
                await asyncio.to_thread(self.assets.clean_temp)
            result.update(await self._let_go(body))
            going = True
        except Exception as exc:  # noqa: BLE001 -- a refusal from git names what to do
            return web.json_response({"error": str(exc) or type(exc).__name__}, status=400)
        finally:
            self.changing = ""
            if not going:
                self.restart_scheduled = False
                self.queue.paused = ""
        self._broadcast({"type": "restarting", "mode": "update"})
        asyncio.get_running_loop().call_later(0.3, self._do_restart)
        return web.json_response({"restarting": True, **result}, status=202)

    async def stop(self, request):
        """Stop the backend. Refused while anything runs or waits, unless the person chose to drop the queue."""
        try:
            body = await request.json()
        except ValueError:
            body = None
        drop = isinstance(body, dict) and body.get("drop_queue") is True
        held = self._cannot_leave()
        if held:
            return web.json_response({"error": held, "installing": sorted(self.installing)}, status=409)
        busy = self._busy_now()
        if (busy["running"] or busy["waiting"]) and not drop:
            return web.json_response({"error": f"{self._what_runs(busy)}. Wait until that has finished, or choose to stop it.",
                                      **busy}, status=409)
        self.queue.paused = "The backend is stopping."
        if drop and not await self._drop_work():
            self.queue.paused = ""
            return web.json_response({"error": "A running job did not stop, so the backend did not stop."}, status=409)
        await self._let_go(body)
        self._broadcast({"type": "stopping"})
        asyncio.get_running_loop().call_later(0.3, self._do_stop)
        return web.json_response({"stopping": True}, status=202)

    def _do_stop(self) -> None:
        self.queue.stop()
        from .__main__ import stop_children
        stop_children()
        os._exit(0)                               # 0, not the restart code: a client that started us lets us go

    def _do_restart(self) -> None:
        self.queue.stop()
        try:
            self.restart_fn()
        except Exception as exc:                  # could not replace the process: carry on as before, and say so
            self.restart_scheduled = False
            self.queue._stop = False
            self.queue.paused = ""
            self.queue.start()
            __import__("logging").getLogger(__name__).error("The restart failed: %s: %s", type(exc).__name__, exc)
            loop = getattr(self, "loop", None)
            event = {"type": "restart_failed", "reason": f"{type(exc).__name__}: {exc}"}
            if loop is not None:
                loop.call_soon_threadsafe(self._broadcast, event)         # this runs on a worker thread: the sockets belong to the loop
            else:
                self._broadcast(event)

    async def page(self, request):
        return web.Response(text=PAGE, content_type="text/html")

    def app(self) -> web.Application:
        app = web.Application(middlewares=[self.guard, answers.middleware()], client_max_size=MAX_CHUNK + 1024)
        app.on_response_prepare.append(answers.mark_started)
        r = app.router
        r.add_get("/api/health", self.health)
        r.add_get("/api/capabilities", self.capabilities)
        r.add_get("/api/system", self.system)
        r.add_get("/api/stats", self.stats)
        r.add_get("/api/readiness", self.readiness)
        r.add_get("/api/log", self.log)
        from backend import modules as _modules
        for method, path, handler in _modules.module_routes():
            r.add_route(method, path, handler)
        from .clip_tools import routes as tool_routes
        from .system_routes import routes as system_routes
        from .training.routes import routes as train_routes
        for method, path, handler in tool_routes(self.tools) + system_routes(self._begin_swap, self._finish_swap) + train_routes(self.trainer):
            r.add_route(method, path, handler)
        r.add_get("/api/encoder-fix", self.encoder_fix_state)
        r.add_post("/api/encoder-fix", self.encoder_fix_start)
        r.add_get("/api/addons", self.addons_get)
        r.add_post("/api/addons", self.addons_set)
        r.add_post("/api/models/rescan", self.models_rescan)
        r.add_get("/api/storage", self.storage)
        r.add_post("/api/storage/clean", self.storage_clean)
        r.add_route("HEAD", "/api/assets/{sha}", self.asset_head)
        r.add_get("/api/assets/{sha}", self.asset_get, allow_head=False)
        r.add_put("/api/assets/{sha}", self.asset_put)
        r.add_post("/api/jobs", self.jobs_post)
        r.add_get("/api/jobs", self.jobs_list)
        r.add_get("/api/jobs/{id}", self.job_get)
        r.add_delete("/api/jobs/{id}", self.job_delete)
        r.add_patch("/api/queue", self.queue_patch)
        r.add_get("/api/events", self.events)
        r.add_post("/api/restart", self.restart)
        r.add_post("/api/update", self.update)
        r.add_post("/api/stop", self.stop)
        r.add_get("/fun/", self.page)
        async def to_page(request):
            raise web.HTTPFound("/fun/")

        r.add_get("/fun", to_page)

        async def started(app):
            self.loop = asyncio.get_running_loop()
            from .stall_watch import StallWatch
            self.stall_watch = StallWatch()
            self.stall_watch.start(self.loop)

        app.on_startup.append(started)
        return app


NEED_LINK = """<!doctype html><meta charset="utf-8"><title>FunUI</title>
<body style="font-family:sans-serif;max-width:32em;margin:4em auto;line-height:1.5">
<h1>FunUI needs its link</h1><p>This server only opens with the link it printed when it started.
Open that link once on this browser, and after that this address just works.</p></body>"""

PAGE = """<!doctype html><meta charset="utf-8"><title>FunUI</title>
<body style="font-family:sans-serif;max-width:32em;margin:4em auto;line-height:1.5">
<h1>FunUI server</h1><p>The server is running. This is only the backend: open FunUI on your own computer and paste the link the server printed in Settings &gt; Backend.</p></body>"""
