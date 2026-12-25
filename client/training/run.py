"""Starting a training run on the backend: checking the plan, sending the set's media, and following the run.

The sets, captions and tags live here (with the media); the learning runs on the backend. Starting sends the items the run uses
(only what the backend does not hold yet), then one frozen request; from then on the page follows the backend's own record of the run.
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from pathlib import Path

from aiohttp import web

from .. import stations
from ..connection import ServerError, file_sha256
from . import find, pick, plan_items, store

BASE = "/api/m/training_lora"
ERROR_STAYS = 15.0               # seconds a failed sending is told to pages that ask
KEYS = ("name", "steps", "learning_rate", "rank", "algorithm", "optimizer", "loss", "grad_accumulation", "resolution",
        "frames", "fps", "start", "seed", "lora_dtype", "gradient_checkpointing", "swap_blocks",
        "preview_every", "save_every", "resume", "trigger", "postfix")


class Sending:
    """The run being handed to the backend: which item is going, or why it could not."""

    def __init__(self):
        self.lock = threading.Lock()
        self.state = None            # None, or {"id", "message", "error", "total", "done", "started", "handing", "read"}
        self.over, self.stopped = threading.Event(), threading.Event()

    def begin(self, total: int):
        with self.lock:
            self.over = threading.Event()                   # set once the backend has the run, or it is certain that it gets none
            self.stopped = threading.Event()
            self.state = {"id": "send" + uuid.uuid4().hex[:8], "message": "Sending the set to the backend", "error": "", "total": total, "done": False,
                          "started": time.time(), "handing": False, "read": 0.0}
            return self.state

    def update(self, state, **kw):
        """Only while `state` is still the sending under way: one that was stopped says nothing any more."""
        with self.lock:
            if self.state is state:
                state.update(kw)

    def hand_over(self, state) -> bool:
        """Right before the backend is asked to start: False when the person stopped it, and from here on a stop is the backend's."""
        with self.lock:
            if self.state is not state or self.stopped.is_set():
                return False
            state.update(handing=True, message="Starting the run")
            return True

    def cancel(self) -> bool:
        """Stops the sending; False when none is under way, or the backend is being asked already."""
        with self.lock:
            s = self.state
            if s is None or s["done"] or s["error"] or s["handing"]:
                return False
            self.stopped.set()
            self.state = None
            return True

    def snapshot(self, steps: int):
        with self.lock:
            s = self.state
            if s is None or s["done"]:
                return None
            if s["error"]:                                   # said for a while, then the backend's own record counts again
                s["read"] = s["read"] or time.time()
                if time.time() - s["read"] > ERROR_STAYS:
                    self.state = None
                    return None
            return {"state": "error" if s["error"] else "queued", "run": s["id"], "set": "", "name": "", "step": 0, "total": steps,
                    "started": s["started"], "message": "" if s["error"] else s["message"], "error": s["error"], "lora": "", "samples": [],
                    "paused": None, "loss": [], "loss_from": 0, "times": [], "step_seconds": None, "last_step_seconds": None, "elapsed": 0}


def plan_request(set_name: str, slots, settings: dict, caps: dict):
    """-> (request or {}, problems). The request holds what the backend needs except the media's bytes."""
    if not isinstance(settings, dict):
        settings = {}
    if not store.valid_name(set_name or ""):
        return {}, ["Pick a training set first."]
    use = str(settings.get("use") or "all")
    from . import USES
    if use not in USES:
        return {}, [f"use is one of {sorted(USES)}"]
    found, problems = plan_items(set_name, use)
    if problems and not found:
        return {}, problems
    if not caps:
        return {}, ["Connect a backend first: the training runs there."]
    train = caps.get("training") or {}
    project = stations.project_of(slots if isinstance(slots, list) else [], caps)
    family = project["model"].get("family")
    if family not in train:
        who = f"The backend cannot train {family}." if family else "Pick a model in the pipeline first."
        return {}, [who + (f" It can train: {', '.join(sorted(train))}." if train and family else "")]
    if project.get("several") or project.get("unread"):
        return {}, [*(project.get("several") or {}).values(), *(f"{n} is still being read by the backend (a big file takes a while the first time). Try again in a moment." for n in project.get("unread") or [])]
    files = project["model"]["files"]
    lacking = [p.replace("_", " ") for p in ("denoiser", "text_encoder", "video_vae", "audio_vae") if p not in files]
    if lacking:
        return {}, [f"The pipeline has no {', '.join(lacking)} file the backend holds: training needs the model, the text encoder and both VAEs."]
    values = {k: settings[k] for k in KEYS if k in settings}
    items = [{"src": it["src"], "name": it["name"], "kind": it["media_kind"], "caption": it["caption"]} for it, _path in found]
    return {"set": set_name, "model": {"family": family, "files": files, **({"weights": project["model"]["weights"]} if project["model"].get("weights") else {})},
            "settings": values, "items": items, "left_out": problems}, []


def send_items(conn, request: dict, say, stopped) -> list:
    """Upload what the backend does not hold yet. -> the items as the backend takes them. `say(text)` tells how far it is; `stopped()` ends it."""
    out = []
    items = request["items"]
    for number, item in enumerate(items, 1):
        if stopped():
            break
        say(f"Sending {number} of {len(items)} to the backend")
        path = find(item["src"])
        if path is None:
            raise ValueError(f"{item['name'] or 'An item'} is no longer there.")
        sha = file_sha256(Path(path))
        done, _have = conn.has(sha)
        if not done:
            conn.upload(Path(path), sha, should_stop=stopped)
        out.append({"asset": sha, "kind": item["kind"], "name": item["name"], "caption": item["caption"]})
    return out


def register(table, base: str, backend, caps_fn) -> None:
    base = base + "/api/m/training_lora"
    sending = Sending()
    wanted = {"steps": 0}
    seen = {"wrote": None}

    def session():
        s = backend.session
        return s if s is not None and s.conn is not None else None

    async def off(fn, *a):
        import asyncio
        return await asyncio.get_running_loop().run_in_executor(None, fn, *a)

    @table.post(base + "/plan")
    async def _plan(req):
        body = await req.json()
        caps = await off(caps_fn, backend)
        request, problems = plan_request(str(body.get("set") or ""), body.get("slots"), body.get("settings"), caps)
        return web.json_response({"request": request, "problems": problems})

    @table.post(base + "/start")
    async def _start(req):
        """Send the media and the request. Answered at once: the page follows the run (or the sending) on /run."""
        body = await req.json()
        conn = session().conn if session() else None
        if conn is None:
            return web.json_response({"why": "Connect a backend first: the training runs there."}, status=409)
        request = body.get("request") if isinstance(body, dict) else None
        if not isinstance(request, dict) or not isinstance(request.get("items"), list):
            return web.json_response({"why": "Send the plan the Train step made."}, status=400)
        def refused():
            """What the backend says to the settings before anything is sent. One that cannot be asked yet (older code) says it at the start."""
            payload = {"model": request.get("model"), "settings": request.get("settings")}
            status, _h, data = conn._request("POST", BASE + "/check", json.dumps(payload).encode(), {"Content-Type": "application/json"}, timeout=30)
            return (json.loads(data or b"{}").get("why") or "The backend refused these settings.") if status == 400 else ""
        try:
            why = await off(refused)
        except (ServerError, OSError, ValueError, RuntimeError) as exc:
            why = "" if getattr(exc, "status", 0) in (404, 405) else str(exc)
        if why:
            return web.json_response({"why": why}, status=400)
        if sending.state is not None and not sending.state["error"] and not sending.state["done"]:
            return web.json_response({"why": "The set is still being sent."}, status=409)
        wanted["steps"] = int((request.get("settings") or {}).get("steps") or 0)
        mine = sending.begin(len(request["items"]))
        over, stopped = sending.over, sending.stopped.is_set

        def work():
            try:
                items = send_items(conn, request, lambda text: sending.update(mine, message=text), stopped)
                if not sending.hand_over(mine):
                    return
                payload = {"set": request["set"], "model": request["model"], "settings": request["settings"], "items": items}
                status, _h, data = conn._request("POST", BASE + "/start", json.dumps(payload).encode(), {"Content-Type": "application/json"}, timeout=120)
                answer = json.loads(data or b"{}")
                if status != 200:
                    raise ValueError(answer.get("why") or answer.get("error") or f"The backend refused the run ({status}).")
                sending.update(mine, done=True)
            except (ServerError, OSError, ValueError, RuntimeError) as exc:
                sending.update(mine, error=str(exc))
            finally:
                over.set()
        threading.Thread(target=work, daemon=True, name="funui-train-send").start()
        return web.json_response({"started": True})

    @table.post(base + "/run/stop")
    async def _stop(_req):
        """While the set is being sent, the stop is this computer's; after that it goes to the backend."""
        if sending.cancel():
            return web.json_response({"stopped": True})
        if (sending.state or {}).get("handing"):
            await off(sending.over.wait, 130)                # the backend is being asked to start: a stop before it answers would find no run
        s = session()
        if s is None:
            return web.json_response({"stopped": False}, status=409)
        try:
            status, _h, data = await off(lambda: s.conn._request("POST", BASE + "/run/stop", b"{}", {"Content-Type": "application/json"}, timeout=60))
        except Exception as exc:  # noqa: BLE001
            return web.json_response({"error": str(exc)}, status=502)
        return web.Response(status=status, body=data, content_type="application/json")

    @table.get(base + "/run")
    async def _run(req):
        s = session()
        mine = sending.snapshot(wanted["steps"])
        if mine is not None:
            return web.json_response(mine)
        if s is None:
            return web.json_response({"state": "idle", "run": "", "step": 0, "total": 0, "loss": [], "loss_from": 0, "times": [], "no_backend": True})
        try:
            status, _h, data = await off(lambda: s.conn._request("GET", f"{BASE}/run?since={int(req.rel_url.query.get('since') or 0)}", None, None, 30))
            now = json.loads(data or b"{}") if status == 200 else {}
        except Exception as exc:  # noqa: BLE001
            return web.json_response({"error": str(exc)}, status=502)
        if isinstance(now, dict) and now.get("state") not in (None, "idle", "training"):          # it paused or ended: a LoRA file was written that the last list of files does not have
            wrote = (now.get("run"), now.get("state"), now.get("step"))
            if wrote != seen["wrote"]:
                seen["wrote"], backend.caps_changed = wrote, True
        return web.Response(status=status, body=data, content_type="application/json")
