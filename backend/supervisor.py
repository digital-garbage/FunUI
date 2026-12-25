"""The control process: a small front door that stays up while the worker (the real server, with the model and the card) is busy,
stuck, restarting or gone.

It listens on the public address, passes every request on to the worker, and answers a few things itself when the worker cannot:
health (the last good answer, marked), the log, and stop, restart and update (a worker that does not answer within a few seconds is
ended and replaced). It never imports torch, so nothing a generation does can slow it down.

Access is the worker's own rule: a request from this machine needs no key. The worker only ever sees this process, so a request from
anywhere else is passed on with `X-Forwarded-For` (which the worker counts as "not this machine"), and Host, Origin and cookies are
passed on unchanged.
"""

from core import log_policy
from core.leaving import hang_up_is_stop

import asyncio
import json
import logging
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Optional

from aiohttp import ClientSession, ClientTimeout, WSMsgType, web
from aiohttp import client_exceptions

from shared import access, door
from shared.door import DIRECT_PORT
from .jobs import drop_saved, left_running
from .training.runbook import UNDER_WAY

log = logging.getLogger("funui.control")

RESTART_CODE = 75


def direct_wanted(env=None) -> bool:
    """The direct door is opt-in: FunUI starts it only when the person asked (the --direct flag, or FUNUI_DIRECT=1)."""
    env = os.environ if env is None else env
    return (env.get("FUNUI_DIRECT") or "").strip().lower() in ("1", "true", "yes", "on")


UPDATE_SECONDS = 900.0               # an update is git and pip: it gets this long while the worker still answers health
PAUSE_SECONDS = 40.0                # a worker that is told to leave gets this long to write a LoRA training down
ASK_SECONDS = 10.0                  # how long the worker has to answer stop, restart or update before it is ended
HEALTH_SECONDS = 3.0
HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailers", "transfer-encoding", "upgrade",
       "content-length", "host"}
WS_SKIP = HOP | {"sec-websocket-key", "sec-websocket-version", "sec-websocket-extensions", "sec-websocket-protocol", "sec-websocket-accept"}


class Supervisor:
    def __init__(self, root: Path, public_host: str, public_port: int, worker_args: List[str], parent_pid: int = 0,
                 worker_port: int = 0, python: str = sys.executable, always_key: bool = False, worker_cmd: Optional[List[str]] = None,
                 remote: Optional[int] = None, address: str = ""):
        self.root = Path(root).expanduser()
        self.public_host, self.public_port = public_host, public_port
        self.worker_port = worker_port or free_port()
        self.worker_args, self.parent_pid, self.python = list(worker_args), parent_pid, python
        self.worker_cmd = worker_cmd
        self.always_key = always_key
        self.key = access.load_key(self.root / "state")
        self.proc: Optional[subprocess.Popen] = None
        self.holding = False                 # the code is being moved by this process: no worker starts until it is done
        self.session: Optional[ClientSession] = None
        self.last_health: Optional[dict] = None
        self.exiting = False
        self.starts: List[float] = []
        self.last_exit = ""
        self.runner: Optional[asyncio.Task] = None
        self.lock = None
        self.direct_on = direct_wanted()      # the door is opt-in
        self.remote = remote                  # a port (0: pick one) when other machines may use the whole backend through the door, else None
        # The ports the door may take, each with the addresses it is reached at.
        self.doors = door.ways_in(remote, address) if remote is not None else [(here, [(public, "")]) for here, public in door.forwarded()] if self.direct_on else []
        self.direct_cert = ""                 # the door's certificate (PEM), given to the client over the SSH connection
        self.direct_print = ""                # its sha256, which the printed link carries
        self.direct = ""                      # "ip:port" of the direct download door once it is open
        self.direct_site = None
        self.route = ""                       # the line that says how files travel, said again in each new worker's log
        self.direct_why = ""                  # why files go over SSH, when they do: said to the client, which says it in its log
        self.code = code_mark()               # this process's own code: when an update moves it, this process starts again too
        self.renew = False                    # set when it should: the caller starts the control process again on the new code

    # --- the worker process ---------------------------------------------------------------------

    def command(self) -> List[str]:
        if self.worker_cmd is not None:
            return [*self.worker_cmd, str(self.worker_port)]
        return [self.python, "-m", "backend", "--worker", "--port", str(self.worker_port), "--parent-pid", str(os.getpid()),
                *self.worker_args]

    def spawn(self) -> None:
        env = {**os.environ, "FUNUI_LAST_EXIT": self.last_exit}        # why the one before left, for the run it was making
        self.last_exit = ""
        self.proc = subprocess.Popen(self.command(), env=env, stdin=subprocess.DEVNULL, cwd=os.getcwd())
        log_policy.detail(log, "The worker started (process %s, port %s).", self.proc.pid, self.worker_port)
        if self.route and log_policy.xverbose:
            asyncio.ensure_future(self.say_route(self.proc))

    async def say_route(self, proc) -> None:
        """Writes the transfer line into the backend's log file, which the Log page shows. The worker starts that file afresh, so the
        line goes in once the worker answers, after it has done so; the line also stays on this process's console."""
        for _ in range(600):
            if self.exiting or proc.poll() is not None:
                return
            if await self.answers():
                break
            await asyncio.sleep(1.0)
        else:
            return
        try:
            with open(self.root / "backend.log", "a", encoding="utf-8") as f:
                f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {self.route}\n")
        except OSError:
            pass

    def kill(self) -> None:
        proc = self.proc
        if proc is None or proc.poll() is not None:
            return
        log.warning("Ending the worker (process %s).", proc.pid)
        try:
            training = (self.root / "state" / "train" / "runs" / UNDER_WAY).is_file()
            proc.terminate()
            try:
                proc.wait(PAUSE_SECONDS if training else 3)            # a LoRA training is written down first, so it can be carried on
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(10)
        except OSError:
            pass
        reap_llama()

    async def keep_worker(self) -> None:
        """Starts the worker and starts it again whenever it leaves, except when it asks to stop (exit code 0)."""
        while not self.exiting:
            while self.holding and not self.exiting:
                await asyncio.sleep(0.2)
            if self.exiting:
                break
            self.spawn()
            while self.proc.poll() is None and not self.exiting:
                await asyncio.sleep(0.3)
            code = self.proc.poll()
            await asyncio.to_thread(reap_llama)        # a worker that left (crashed, ended, restarting) leaves no llama-server holding the card
            while self.holding and not self.exiting:          # a forced update is still moving the code: look at it after it has moved
                await asyncio.sleep(0.2)
            if self.exiting or code == 0:
                break
            if code == RESTART_CODE or code_mark() != self.code:
                # An update moved the code. The worker would start on it, but this process (the port, the direct door, the log) would
                # keep the old code until the machine restarts, so it starts again whole.
                log.info("The server restarts whole: the control process starts again too.")
                self.renew = True
                break
            now = time.monotonic()
            if await asyncio.to_thread(left_running, self.root / "state"):
                self.starts = []                          # a run brought it down: that run is failed at the next start, so this cannot go round for ever
            self.starts = [t for t in self.starts if now - t < 60] + [now]
            if code != RESTART_CODE and len(self.starts) > 5:
                log.error("The worker keeps stopping (code %s). Giving up.", code)
                break
            self.last_exit = {-9: "ended by the system, most often because the computer's memory ran out", -11: "it crashed inside native code",
                              -6: "it aborted inside native code"}.get(code, "")
            log.info("The worker left with code %s%s; starting it again.", code, f" ({self.last_exit})" if self.last_exit else "")
            await asyncio.sleep(0.5 if code == RESTART_CODE else 2.0)
        self.exiting = True
        asyncio.get_running_loop().call_soon(self.stop_loop)

    def stop_loop(self) -> None:
        raise web.GracefulExit()

    # --- passing requests on --------------------------------------------------------------------

    def target(self, request: web.Request) -> str:
        return f"http://127.0.0.1:{self.worker_port}{request.rel_url}"

    def forward_headers(self, request: web.Request, skip=HOP) -> dict:
        out = {k: v for k, v in request.headers.items() if k.lower() not in skip}
        out["Host"] = request.headers.get("Host", "")
        peer = request.remote
        if request.secure:
            out["X-Forwarded-Proto"] = "https"
        if request.secure or not access._loopback(peer):
            old = request.headers.get("X-Forwarded-For")
            out["X-Forwarded-For"] = f"{old}, {peer}" if old else str(peer)
        return out

    def down(self) -> web.Response:
        return web.json_response({"error": "The server is starting or restarting. Try again in a moment."}, status=503)

    async def proxy(self, request: web.Request, body: Optional[bytes] = None, timeout: Optional[float] = None):
        if request.headers.get("Upgrade", "").lower() == "websocket":
            return await self.proxy_socket(request)
        data = body if body is not None else (request.content if request.can_read_body else None)
        try:
            up = await self.session.request(request.method, self.target(request), headers=self.forward_headers(request), data=data,
                                            allow_redirects=False, auto_decompress=False,
                                            timeout=ClientTimeout(total=timeout, sock_connect=3) if timeout else None)
        except (client_exceptions.ClientConnectionError, ConnectionError):
            return self.down()
        except asyncio.TimeoutError:
            raise
        async with up:
            resp = web.StreamResponse(status=up.status, reason=up.reason)
            for k, v in up.headers.items():
                if k.lower() not in HOP:
                    resp.headers.add(k, v)
            if "Content-Length" in up.headers and request.method != "HEAD":
                resp.content_length = int(up.headers["Content-Length"])
            elif request.method == "HEAD" and "Content-Length" in up.headers:
                resp.headers["Content-Length"] = up.headers["Content-Length"]
            try:
                await resp.prepare(request)
                if request.method != "HEAD":
                    async for piece in up.content.iter_chunked(1 << 16):
                        await resp.write(piece)
                await resp.write_eof()
            except (ConnectionResetError, client_exceptions.ClientConnectionResetError):
                pass                                   # the caller went away mid-answer (a stopped download): the upstream answer is let go of here
            return resp

    async def proxy_socket(self, request: web.Request):
        ours = web.WebSocketResponse(heartbeat=25.0)
        headers = self.forward_headers(request, skip=WS_SKIP)
        try:
            theirs = await self.session.ws_connect(self.target(request).replace("http://", "ws://", 1), headers=headers,
                                                   heartbeat=25.0)
        except (client_exceptions.ClientError, ConnectionError, asyncio.TimeoutError, OSError):
            return self.down()
        await ours.prepare(request)

        async def pump(src, dst):
            async for msg in src:
                if msg.type == WSMsgType.TEXT:
                    await dst.send_str(msg.data)
                elif msg.type == WSMsgType.BINARY:
                    await dst.send_bytes(msg.data)
                else:
                    break
            await dst.close()

        jobs = [asyncio.ensure_future(pump(ours, theirs)), asyncio.ensure_future(pump(theirs, ours))]
        try:
            await asyncio.wait(jobs, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for job in jobs:
                job.cancel()
            await theirs.close()
            await ours.close()
        return ours

    # --- what this process answers itself -------------------------------------------------------

    def allowed(self, request: web.Request) -> bool:
        return access.allowed(request, self.key, self.always_key)

    def refused(self, request: web.Request) -> Optional[web.Response]:
        """The refusal for what this process answers without the worker, whose own checks these are too; None for a caller who may."""
        if access.other_site(request):
            return web.json_response({"error": "Requests from other sites are refused."}, status=403)
        if not self.allowed(request):
            return web.json_response({"error": "This server needs its key. Open the link the server printed."}, status=401)
        return None

    async def health(self, request: web.Request):
        if not self.allowed(request):
            return web.json_response({"error": "This server needs its key. Open the link the server printed."}, status=401)
        try:
            up = await self.session.get(self.target(request), headers=self.forward_headers(request), timeout=ClientTimeout(total=HEALTH_SECONDS))
            async with up:
                if up.status == 200:
                    self.last_health = await up.json()
                    return web.json_response(self.last_health)
                text = await up.text()
                return web.Response(text=text, status=up.status, content_type=up.content_type)
        except (client_exceptions.ClientError, ConnectionError, asyncio.TimeoutError, OSError, ValueError):
            if self.last_health is not None and self.proc is not None and self.proc.poll() is None:
                return web.json_response({**self.last_health, "unresponsive": True})
            return self.down()

    async def log_page(self, request: web.Request):
        """The log is a file: it is read here, so it loads however busy the worker is."""
        no = self.refused(request)
        if no is not None:
            return no
        from . import logfile
        try:
            limit = int(request.query.get("limit", 600))
        except ValueError:
            limit = 600
        return web.json_response(await asyncio.to_thread(logfile.recent, self.root, limit, request.query.get("previous") == "1"))

    async def control(self, request: web.Request):
        """Stop, restart and update: the worker answers them when it can; when it does not within a few seconds and the person chose to
        drop what runs, it is ended and the thing is done here."""
        no = self.refused(request)
        if no is not None:
            return no
        raw = await request.read()
        try:
            body = json.loads(raw or b"null")
        except ValueError:
            body = None
        drop = isinstance(body, dict) and body.get("drop_queue") is True
        action = request.path.rsplit("/", 1)[-1]
        wait = UPDATE_SECONDS if action == "update" and await self.answers() else ASK_SECONDS    # a slow update is not a hung worker
        try:
            return await self.proxy(request, body=raw, timeout=wait)
        except asyncio.TimeoutError:
            if not drop:
                return web.json_response({"error": "The server did not answer in time. Try again and agree to stop what it is doing to force it."}, status=504)
        return await self.force(action, body)

    async def answers(self) -> bool:
        """Whether the worker answers its health call now."""
        try:
            up = await self.session.get(self.target_of("/api/health"), timeout=ClientTimeout(total=HEALTH_SECONDS))
            async with up:
                return up.status == 200
        except (client_exceptions.ClientError, ConnectionError, asyncio.TimeoutError, OSError):
            return False

    def target_of(self, path: str) -> str:
        return f"http://127.0.0.1:{self.worker_port}{path}"

    async def end_and_drop(self) -> None:
        """The worker is ended and what it had to do is cancelled, before another one can read it."""
        held, self.holding = self.holding, True
        try:
            await asyncio.to_thread(self.kill)
            await asyncio.to_thread(drop_saved, self.root / "state")
        finally:
            self.holding = held

    async def let_go(self, body) -> None:
        """The results the app says it has (`done_with`) go, as the worker itself would have done."""
        done = body.get("done_with") if isinstance(body, dict) else None
        if isinstance(done, list) and done:
            from .assets import Assets
            await asyncio.to_thread(Assets(self.root).clean_store, done)

    async def force(self, action: str, body) -> web.Response:
        log.warning("The worker did not answer %s: doing it from the control process.", action)
        if action == "restart":
            if not isinstance(body, dict) or body.get("mode") not in ("clean", "keep"):
                return web.json_response({"error": "Say whether to clean or keep."}, status=400)
            await self.end_and_drop()
            await self.let_go(body)
            cleaned = 0
            if body["mode"] == "clean":                              # the worker is gone, so its temp folder can be emptied from here
                from .assets import Assets
                cleaned = await asyncio.to_thread(Assets(self.root).clean_temp)
            return web.json_response({"restarting": True, "forced": True, "mode": body["mode"], "cleaned": cleaned}, status=202)
        if action == "stop":
            self.exiting = True
            await self.end_and_drop()
            await self.let_go(body)
            asyncio.get_running_loop().call_later(0.3, self.stop_loop)
            return web.json_response({"stopping": True, "forced": True}, status=202)
        if action == "update":
            branch = str((body or {}).get("branch") or "").strip() if isinstance(body, dict) else ""
            commit = str((body or {}).get("commit") or "").strip() if isinstance(body, dict) else ""
            if not branch:
                return web.json_response({"error": "Say which branch."}, status=400)
            if commit and not all(ch in "0123456789abcdef" for ch in commit.lower()):
                return web.json_response({"error": "That is not a commit."}, status=400)
            self.holding = True                       # the worker that starts after this one is ended must see the moved code, whole
            try:
                await self.end_and_drop()
                try:
                    from .codemove import move_code
                    result = await asyncio.to_thread(move_code, branch, commit)
                except Exception as exc:  # noqa: BLE001 -- git names what to do
                    return web.json_response({"error": str(exc) or type(exc).__name__}, status=400)
                await self.let_go(body)
            finally:
                self.holding = False
            return web.json_response({"restarting": True, "forced": True, **result}, status=202)
        return web.json_response({"error": "Unknown action."}, status=400)

    # --- the direct door for downloads ----------------------------------------------------------

    async def open_direct(self, host: str = "0.0.0.0", port: int = DIRECT_PORT, public: str = "") -> bool:
        """A second door, https, for callers with the key. With --remote it serves everything, for machines that do not come over SSH.
        Else files only (results down, pictures and clips up): a client connected through SSH
        moves its files here, straight over the internet, instead of through the one SSH connection, which a long route holds to a few
        Mbit/s; SSH carries the rest, and the files too when this door does not answer."""
        app = web.Application(client_max_size=0)

        async def asset(request):
            if not access.key_ok(request, self.key):
                return web.json_response({"error": "This door needs the server's key."}, status=401)
            return await self.proxy(request)

        async def ping(request):
            if not access.key_ok(request, self.key):
                return web.json_response({"error": "This door needs the server's key."}, status=401)
            return web.json_response({"ok": True})
        app.router.add_get("/api/assets/{sha}", asset)
        app.router.add_put("/api/assets/{sha}", asset)
        app.router.add_get("/api/direct/ping", ping)
        if self.remote is not None:
            self.add_routes(app.router)
        runner = web.AppRunner(app, access_log=None)
        await runner.setup()
        import ssl
        try:
            tls, self.direct_cert, self.direct_print = door.tls(self.root / "state")
            site = web.TCPSite(runner, host, port, ssl_context=tls)
            await site.start()
        except (ImportError, AttributeError):
            await runner.cleanup()
            self.direct_why = "the Python package cryptography is missing or too old. Run the installer again, or: pip install -U cryptography"
            return False
        except OSError as exc:
            await runner.cleanup()
            if isinstance(exc, (PermissionError, ssl.SSLError)) or getattr(exc, "errno", 0) not in (98, 48, 10048):
                self.direct_why = f"the direct door could not start ({exc})"
                return False
            return False                               # something else listens there: the next forwarded port is tried
        self.direct_site, self.direct = runner, public
        self.route = f"File transfers go over {self.direct} (port {port} here, encrypted); SSH is the fallback."
        log_policy.detail(log, self.route)
        return True

    async def direct_info(self, request: web.Request):
        """For a client on this machine or through its SSH tunnel only: where the direct door is, and the key it asks for."""
        if not access.is_local(request):
            return web.json_response({"error": "Asked from this machine only."}, status=403)
        no = self.refused(request)
        if no is not None:
            return no
        if not self.direct or self.direct_site is None:
            return web.json_response({"address": "", "why": self.direct_why})
        return web.json_response({"address": self.direct, "key": self.key, "certificate": self.direct_cert})

    # --- running --------------------------------------------------------------------------------

    def tell_links(self, reached) -> None:
        shown = door.shown(self.key, self.root / "state")
        door.tell([(f"https://{public}/fun/?key={shown}&cert={self.direct_print}", note) for public, note in reached],
                  "Paste the link in Settings > Backend of FunUI on that machine. Anyone who has it can use this backend, so keep it to yourself.")

    def add_routes(self, r) -> None:
        r.add_get("/api/health", self.health)
        r.add_get("/api/log", self.log_page)
        r.add_get("/api/direct", self.direct_info)
        r.add_get("/api/control", lambda request: web.json_response({"restarts_whole": True}))   # a worker asks before it restarts
        for action in ("restart", "update", "stop"):
            r.add_post(f"/api/{action}", self.control)
        r.add_route("*", "/{tail:.*}", self.proxy)

    def app(self) -> web.Application:
        app = web.Application(client_max_size=0)
        self.add_routes(app.router)

        async def start(app):
            self.session = ClientSession(auto_decompress=False, timeout=ClientTimeout(total=None, sock_connect=3))
            for here, reached in self.doors:
                if await self.open_direct(port=here, public=reached[0][0]):
                    if self.remote is not None:
                        self.tell_links(reached)
                    break
            else:
                self.direct_why = self.direct_why or ("the direct door is off: start the server with --direct to turn it on" if not self.direct_on and self.remote is None
                                   else ("every forwarded port is in use on the server" if self.doors else "the server forwards no port FunUI can see"))
                self.route = f"File transfers go over SSH: {self.direct_why}."
                log_policy.detail(log, self.route)
                if self.remote is not None:
                    print(f"\nOther machines cannot open this server: {self.direct_why}\n", flush=True)
            self.runner = asyncio.ensure_future(self.keep_worker())          # after the door: each worker's log names the way files go

        async def stop(app):
            self.exiting = True
            if self.runner:
                self.runner.cancel()
            await asyncio.to_thread(self.kill)
            if self.direct_site is not None:
                await self.direct_site.cleanup()
            await self.session.close()
        app.on_startup.append(start)
        app.on_cleanup.append(stop)
        return app

    def run(self) -> None:
        try:
            signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
        except (ValueError, OSError):
            pass
        hang_up_is_stop()
        web.run_app(self.app(), host=self.public_host, port=self.public_port, print=None, access_log=None, handle_signals=True)


def reap_llama() -> None:
    """End the enhancer's llama-server processes whose backend is gone. The worker ends its own before a clean restart; one that was
    killed or crashed cannot, and each such server holds about 12 GB of the card."""
    try:
        from engine.modules.prompt_enhancer import prism
        n = prism.reap()
        if n:
            log.info("Ended %s llama-server process%s left by the worker.", n, "" if n == 1 else "es")
    except Exception as exc:  # noqa: BLE001 -- never stand in the way of a restart
        log.warning("Could not check for leftover llama-server processes: %s", exc)


def code_mark() -> tuple:
    """What the backend's own code is now: each file's name, size and time. Changes when an update moves the code."""
    here = Path(__file__).resolve().parent
    out = []
    for f in sorted([*here.glob("*.py"), *(here.parent / "core").glob("*.py")]):
        try:
            st = f.stat()
        except OSError:
            continue
        out.append((f.name, st.st_size, st.st_mtime_ns))
    return tuple(out)


def free_port() -> int:
    import socket
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]
