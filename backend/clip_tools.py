"""Finishing tools for a clip that already exists: Upscale (an upscale model or NVIDIA RTX Super Resolution) and Interpolate
(NVIDIA RTX Frame Generation).

The clip is an asset the client sent; the new file becomes an asset the client fetches. The work runs as a tool job of its
own, one at a time (the RTX effects keep one buffer per kind, and an upscale model needs the card), apart from generation
jobs. Ported from v5's Render/Interpolate modules; the upscale model is read by spandrel (the library ComfyUI itself uses).
"""

import contextlib
import json
import logging
import os
import threading
import uuid
from pathlib import Path
from typing import Dict, List, Optional

from aiohttp import web

from core import nvidia, video_pipe

log = logging.getLogger(__name__)

CARD = "cuda"             # where the RTX effects run (a test points it at the processor)
TILE = 512                 # the side of the pictures an upscale model is given at a time
OVERLAP = 24               # picture around each tile that is cut off again, so the seams do not show
KEEP_JOBS = 50

FG_MODES = ("LOW", "MEDIUM", "HIGH")
FG_MAX = 4
FG_NAME = "NVIDIA RTX Frame Generation"
VSR_NAME = "NVIDIA RTX Super Resolution"
_LEVELS = ("LOW", "MEDIUM", "HIGH", "ULTRA")
VSR_QUALITIES = ("BICUBIC", *_LEVELS, *(f"DENOISE_{l}" for l in _LEVELS), *(f"DEBLUR_{l}" for l in _LEVELS),
                 *(f"HIGHBITRATE_{l}" for l in _LEVELS), "STREAMING_MEDIUM", "STREAMING_ULTRA")
SAME_SIZE = ("DENOISE_", "DEBLUR_")
VSR_DEFAULTS = {"quality": "ULTRA", "resize": "scale", "scale": 2.0, "width": 1920, "height": 1080, "strength": 1.0, "tenbit": False}
FG_DEFAULTS = {"mode": "MEDIUM", "multiplier": 2, "tenbit": False}


class ToolError(Exception):
    """Something the person can act on, in a sentence."""


class Stopped(Exception):
    pass


def _object(raw, what):
    try:
        given = json.loads(raw) if isinstance(raw, str) and raw.strip() else (raw or {})
    except ValueError as exc:
        raise ValueError(f"{what} options are not valid JSON: {exc}") from exc
    if not isinstance(given, dict):
        raise ValueError(f"{what} options must be an object.")
    return given


def frame_options(raw) -> dict:
    """The Interpolate choices, checked. A value out of range is refused by name, never quietly swapped."""
    o = {**FG_DEFAULTS, **_object(raw, "Frame generation")}
    if o["mode"] not in FG_MODES:
        raise ValueError(f"Frame generation mode {o['mode']!r} is not one of: {', '.join(FG_MODES)}")
    if isinstance(o["multiplier"], bool) or not isinstance(o["multiplier"], int) or not 2 <= o["multiplier"] <= FG_MAX:
        raise ValueError(f"Frame generation multiplier must be a whole number from 2 to {FG_MAX}.")
    if not isinstance(o["tenbit"], bool):
        raise ValueError("Frame generation tenbit must be true or false.")
    return o


def rtx_options(raw) -> dict:
    """The RTX Super Resolution choices (names and ranges follow NVIDIA's own node), checked."""
    o = {**VSR_DEFAULTS, **_object(raw, "RTX")}
    if o["quality"] not in VSR_QUALITIES:
        raise ValueError(f"RTX quality {o['quality']!r} is not one of: {', '.join(VSR_QUALITIES)}")
    if o["resize"] not in ("scale", "size"):
        raise ValueError("RTX resize must be 'scale' or 'size'.")
    for key, lo, hi in (("scale", 1.0, 4.0), ("strength", 0.0, 1.0), ("width", 64, 8192), ("height", 64, 8192)):
        if not isinstance(o[key], (int, float)) or isinstance(o[key], bool) or not lo <= o[key] <= hi:
            raise ValueError(f"RTX {key} must be a number from {lo} to {hi}.")
    if not isinstance(o["tenbit"], bool):
        raise ValueError("RTX tenbit must be true or false.")
    return o


def rtx_size(w, h, o):
    """Output size: the input's own for denoise/deblur, else the scale or the target, each snapped to a multiple of 8."""
    if o["quality"].startswith(SAME_SIZE):
        return w, h
    ow, oh = (int(w * o["scale"]), int(h * o["scale"])) if o["resize"] == "scale" else (int(o["width"]), int(o["height"]))
    snap = lambda v: max(8, round(v / 8) * 8)          # noqa: E731
    return snap(ow), snap(oh)


def rtx_gap(what: str) -> str:
    """Why this server cannot run an NVIDIA RTX effect ('' when it can)."""
    try:
        import torch
        if not torch.cuda.is_available():
            return "This server has no NVIDIA card."
    except ImportError:
        return "This server has no NVIDIA card."
    try:
        import nvvfx
    except (ImportError, ValueError):
        return f"{what} needs the NVIDIA RTX add-on: open it in Settings > Models & Pipeline and press Install."
    except Exception as exc:  # noqa: BLE001 -- its own library may refuse to load in any way; the other tools go on
        return f"The NVIDIA RTX add-on is installed but does not load here ({type(exc).__name__}: {exc}). Install it again in Settings > Models & Pipeline."
    if what == VSR_NAME and not hasattr(nvvfx, "VideoSuperRes"):
        return f"The installed RTX add-on is too old for {what}: install it again in Settings > Models & Pipeline."
    if what == FG_NAME and not hasattr(getattr(nvvfx, "VideoFrameGeneration", None), "Mode"):
        return "The installed RTX add-on has no frame generation yet (it updates when switched on again)."
    return ""


def make_frames(o):
    """-> a function [B,H,W,3] float 0-1 -> the same frames with the in-between ones added, remembering the last frame it saw."""
    why = rtx_gap(FG_NAME)
    if why:
        raise ToolError(why)
    import torch
    from nvvfx import VideoFrameGeneration
    mult, last = o["multiplier"], [None]

    def effect(h, w):
        def build():
            kw = {"image_encoding": VideoFrameGeneration.ImageEncoding.RGB10A2} if o["tenbit"] else {}
            e = VideoFrameGeneration(getattr(VideoFrameGeneration.Mode, o["mode"]), **kw)
            e.input_width, e.input_height, e.frame_multiplier = w, h, mult
            try:
                e.load()
            except Exception as exc:                  # noqa: BLE001 -- NvVFXError: say what to do, not just the SDK code
                raise ToolError(f"{FG_NAME} could not start ({exc}).{nvidia.ngx_hint()}") from exc
            return e
        return nvidia.held("framegen", (o["mode"], o["tenbit"], mult, h, w), build)

    def run(x):
        out = []
        for frame in x:
            h, w = frame.shape[0], frame.shape[1]
            f = frame.to(CARD, torch.float32).permute(2, 0, 1).contiguous()
            cur = nvidia.pack10(f) if o["tenbit"] else f
            if last[0] is not None:
                for i in range(1, mult):
                    res = effect(h, w).run(last[0], cur, frame_index=i)
                    y = torch.from_dlpack(res.image).clone()      # the effect reuses its buffer: copy before the next call
                    out.append((nvidia.unpack10(y) if o["tenbit"] else y).permute(1, 2, 0))
            out.append(f.permute(1, 2, 0))
            last[0] = cur
        return torch.stack(out)
    return run


def make_rtx(o):
    """-> the upscale function of NVIDIA RTX Super Resolution for these (checked) options."""
    why = rtx_gap(VSR_NAME)
    if why:
        raise ToolError(why)
    import torch
    from nvvfx import VideoSuperRes
    quality = getattr(VideoSuperRes.QualityLevel, o["quality"], None)
    if quality is None:
        raise ToolError(f"This nvidia-vfx has no quality level {o['quality']}.")

    def effect(h, w):
        def build():
            kw = {"quality": quality}
            if o["strength"] < 1.0:
                kw["strength"] = o["strength"]
            if o["tenbit"]:
                kw["image_encoding"] = VideoSuperRes.ImageEncoding.RGB10A2
            e = VideoSuperRes(**kw)
            e.output_width, e.output_height = rtx_size(w, h, o)
            try:
                e.load()
            except Exception as exc:                  # noqa: BLE001 -- NvVFXError: say what to do, not just the SDK code
                raise ToolError(f"{VSR_NAME} could not start ({exc}).{nvidia.ngx_hint()}") from exc
            return e
        return nvidia.held("vsr", (o["quality"], o["strength"], o["tenbit"], h, w, rtx_size(w, h, o)), build)

    def run(x):
        out = []
        for frame in x:
            h, w = frame.shape[0], frame.shape[1]
            f = frame.to(CARD, torch.float32).permute(2, 0, 1).contiguous()
            res = effect(h, w).run(nvidia.pack10(f) if o["tenbit"] else f)
            y = torch.from_dlpack(res.image).clone()
            out.append((nvidia.unpack10(y) if o["tenbit"] else y).permute(1, 2, 0))
        return torch.stack(out)
    return run


def reader():
    """The library that reads upscale models."""
    try:
        import spandrel
    except ImportError as exc:
        raise ToolError("Upscale models need the spandrel library on the server (it is part of the backend install: update or reinstall the backend).") from exc
    except Exception as exc:                          # noqa: BLE001 -- torchvision made for another torch fails with an error of its own
        raise ToolError(f"The spandrel library on the server does not load ({exc}): one of its packages does not fit this torch. Update or reinstall the backend.") from exc
    return spandrel


def make_model(path, device, interrupted=lambda: None):
    """-> the upscale function of an upscale model file (any architecture spandrel reads), run tile by tile."""
    import torch
    spandrel = reader()
    ImageModelDescriptor, ModelLoader = spandrel.ImageModelDescriptor, spandrel.ModelLoader
    try:
        model = ModelLoader().load_from_file(str(path))
    except Exception as exc:                          # noqa: BLE001 -- a file that is not an image model, said plainly
        raise ToolError(f"{Path(path).name} could not be read as an upscale model: {exc}") from exc
    if not isinstance(model, ImageModelDescriptor):
        raise ToolError(f"{Path(path).name} is not an image upscale model.")
    model.to(device).eval()
    state = {"tile": TILE}

    def one(x, tile):
        """x: [1,3,H,W] on the device -> [1,3,H*s,W*s], in tiles with a margin that is cut off again."""
        _, _, h, w = x.shape
        s = model.scale
        out = torch.zeros(1, 3, h * s, w * s, dtype=torch.float32)
        for top in range(0, h, tile):
            for left in range(0, w, tile):
                interrupted()
                t0, l0 = max(0, top - OVERLAP), max(0, left - OVERLAP)
                t1, l1 = min(h, top + tile + OVERLAP), min(w, left + tile + OVERLAP)
                with torch.inference_mode():
                    y = model(x[:, :, t0:t1, l0:l1]).float().clamp(0, 1).cpu()
                bt, bl = (top - t0) * s, (left - l0) * s
                ht, wd = min(tile, h - top) * s, min(tile, w - left) * s
                out[:, :, top * s:top * s + ht, left * s:left * s + wd] = y[:, :, bt:bt + ht, bl:bl + wd]
        return out

    def run(frames):
        done = []
        for frame in frames:
            x = frame.permute(2, 0, 1).unsqueeze(0).to(device, torch.float32)
            while True:
                try:
                    y = one(x, state["tile"])
                    break
                except torch.OutOfMemoryError:        # a smaller tile, until it fits or cannot get smaller
                    if device.type != "cuda" or state["tile"] <= 64:
                        raise ToolError("The card ran out of memory for this upscale model, even in small tiles.") from None
                    torch.cuda.empty_cache()
                    state["tile"] //= 2
            done.append(y[0].permute(1, 2, 0))
        return torch.stack(done)
    return run


TOOL_ROOM = 10 << 30                # card room a clip tool (RTX upscale or frame generation) is given before it starts


class Tools:
    """The tool jobs of this server: started with a clip asset, polled, stopped, their result an asset."""

    def __init__(self, assets, library, temp: Path, device, runner=None):
        self.assets, self.library, self.temp, self.device = assets, library, Path(temp), device
        self.runner = runner                       # a tool takes the card's turn like a generation does, and frees what generation keeps there first
        self.jobs: Dict[str, dict] = {}
        self.stops: Dict[str, threading.Event] = {}
        self.turn = threading.Lock()
        self.lock = threading.Lock()

    # -- what this server can do
    def info(self) -> dict:
        gap = rtx_gap(VSR_NAME)
        fg_gap = rtx_gap(FG_NAME)
        models = [f["name"] for f in self.library.listing() if f["kind"] == "upscaler"]
        return {"upscale": {"models": sorted(set(models)), "rtx": None if gap else {"name": VSR_NAME, "qualities": list(VSR_QUALITIES)}, "rtx_why": gap},
                "interpolate": {"rtx": None if fg_gap else {"name": FG_NAME, "modes": list(FG_MODES), "max_multiplier": FG_MAX}, "rtx_why": fg_gap}}

    def busy(self) -> int:
        """How many tool jobs are queued or running. A restart waits for these like it waits for generations."""
        with self.lock:
            return sum(1 for j in self.jobs.values() if j.get("state") in ("queued", "running"))

    # -- jobs
    def start(self, tool: str, sha: str, name: str, options: dict, model: str = "", shas=None) -> str:
        """`shas`: the pieces of a video the server already holds, each worked on by itself (and sent back as pieces), in place of one clip."""
        if tool not in ("upscale", "interpolate"):
            raise ValueError(f"There is no clip tool {tool!r}.")
        pieces = [str(x) for x in (shas or [])]
        for one in (pieces or [sha]):
            self.assets.check_name(one)
            if not self.assets.has(one):
                raise ValueError("The server does not hold that clip (upload it first)." if not pieces else
                                 "The server no longer holds all the pieces of that video (send the whole video instead).")
        if tool == "interpolate":
            options = frame_options(options)
        elif model == VSR_NAME:
            options = rtx_options(options)
        elif not model:
            raise ValueError("Choose an upscale model.")
        job = uuid.uuid4().hex
        with self.lock:
            self.jobs[job] = {"state": "queued"}
            self.stops[job] = threading.Event()
            for old in [k for k, v in self.jobs.items() if v["state"] in ("done", "error", "stopped")][:max(0, len(self.jobs) - KEEP_JOBS)]:
                self.jobs.pop(old, None)
                self.stops.pop(old, None)
        threading.Thread(target=self._work, args=(job, tool, sha, name, options, model, pieces), daemon=True, name=f"funui-tool-{tool}").start()
        return job

    def get(self, job: str) -> Optional[dict]:
        with self.lock:
            got = self.jobs.get(job)
            return dict(got) if got else None

    def stop(self, job: str) -> bool:
        with self.lock:
            got = self.jobs.get(job)
            if not got or got["state"] not in ("queued", "running"):
                return False
            self.stops[job].set()
        return True

    def _set(self, job, **state):
        with self.lock:
            self.jobs[job] = state

    @contextlib.contextmanager
    def _my_turn(self, interrupted):
        """One tool at a time, waited for in short steps, so a tool that is still waiting hears Stop."""
        while not self.turn.acquire(timeout=0.5):
            interrupted()
        try:
            yield
        finally:
            self.turn.release()

    def _card(self, job, interrupted):
        """The card's turn (the runner's lock) taken in short waits, so Stop still works while a generation holds it; what the runner keeps
        on the card is let go of before the tool uses it, and the next generation loads what it needs again."""
        runner = self.runner
        lock = getattr(runner, "exclusive", None)
        if lock is None:
            return contextlib.nullcontext()

        @contextlib.contextmanager
        def held():
            self._set(job, state="queued", waiting="A generation or training run is using the card: this starts after it.")
            while not lock.acquire(timeout=0.5):
                interrupted()
            try:
                try:
                    runner.memory.release_all()
                    runner.memory.room_for_outside(TOOL_ROOM)          # a part that has the card as its home gives it up only if the tool would not fit beside it
                except Exception:  # noqa: BLE001 -- freeing is a courtesy; the tool still runs
                    log.warning("could not free the card before a clip tool", exc_info=True)
                interrupted()                                          # freeing the card can take a while: a Stop given meanwhile ends it here
                yield
            finally:
                lock.release()
                try:
                    import torch
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception:  # noqa: BLE001
                    pass
        return held()

    def _possible(self, tool, model):
        """Refuses what this server cannot run at all; -> the upscale model's file when one is used."""
        why = rtx_gap(FG_NAME) if tool == "interpolate" else rtx_gap(VSR_NAME) if model == VSR_NAME else ""
        if why:
            raise ToolError(why)
        if tool == "interpolate" or model == VSR_NAME:
            return None
        there = [(f, shown) for f, shown in self.library.named() if f.kind == "upscaler"]
        called = [f for f, shown in there if shown["name"] == model] or [f for f, shown in there if model in shown["also"]]
        if len(called) > 1:
            raise ToolError(f"This server has {len(called)} different upscale models called {model} now. Pick the one you mean.")
        found = called[0] if called else None
        if found is None:
            raise ToolError(f"{model} is not among this server's upscale models.")
        reader()
        return found

    def _work(self, job, tool, sha, name, options, model, pieces=()):
        stop = self.stops[job]

        def interrupted():
            if stop.is_set():
                raise Stopped()
        dst, made, whole = None, [], False
        try:
            found = self._possible(tool, model)                                     # before the wait, and before generation's models leave the card
            with self._my_turn(interrupted), self._card(job, interrupted):          # one tool at a time, and never beside a generation or a training run
                interrupted()
                self._set(job, state="running")
                self.temp.mkdir(parents=True, exist_ok=True)
                if tool == "interpolate":
                    fn, tag, factor = make_frames(options), f"x{options['multiplier']}", options["multiplier"]
                elif model == VSR_NAME:
                    fn, tag, factor = make_rtx(options), "rtx_" + options["quality"].lower(), 1
                else:
                    fn, tag, factor = make_model(found.path, self.device, interrupted), Path(model).stem, 1
                out = video_pipe.free_name(str(self.temp), name or "clip.mp4", tag)
                frames = 0
                for k, one in enumerate(pieces or [sha]):
                    if pieces:                                             # each piece of a streamed video by itself: no whole video is sent, joined or encoded again
                        self._set(job, state="running", done=k, of=len(pieces))
                    dst = os.path.join(str(self.temp), f"{k:05d}-{out}")
                    frames += video_pipe.stream_file(str(self.assets.path(one)), dst, fn, interrupted, factor, part=bool(pieces))
                    made.append(self.assets.put_file(dst, "video"))
                    dst = None
            result = {"sha": made[-1], "name": out, "frames": frames}
            if pieces:
                result["shas"] = made
            whole = True
            self._set(job, state="done", result=result)
            log.info("%s of %s: %s frames -> %s", tool, name, frames, made[-1][:12])
        except Stopped:
            self._set(job, state="stopped")
        except video_pipe.ClipError as exc:
            self._set(job, state="error", error=str(exc))
        except ToolError as exc:
            self._set(job, state="error", error=str(exc))
        except Exception as exc:                                   # noqa: BLE001 -- said to the page, not lost
            log.exception("clip tool failed")
            self._set(job, state="error", error=f"{type(exc).__name__}: {exc}")
        finally:
            for sha_made in () if whole else made:                    # the pieces of a clip that was not finished are of no use
                self.assets.discard(sha_made)
            if dst and os.path.exists(dst):
                os.remove(dst)


def routes(tools: "Tools") -> List[tuple]:
    """[(METHOD, path, handler)] for the server's router."""
    def bad(detail, status=400):
        return web.json_response({"error": detail, "detail": detail}, status=status)

    async def info(_req):
        import asyncio
        return web.json_response(await asyncio.to_thread(tools.info))

    async def run(req):
        try:
            body = await req.json()
        except Exception:                                          # noqa: BLE001
            body = None
        if not isinstance(body, dict):
            return bad("Send {tool, sha, name, options, model}.")
        try:
            shas = body.get("shas")
            job = tools.start(str(body.get("tool") or ""), str(body.get("sha") or ""), str(body.get("name") or ""),
                              body.get("options") or {}, str(body.get("model") or ""), shas if isinstance(shas, list) else None)
        except ValueError as exc:
            return bad(str(exc))
        return web.json_response({"job_id": job})

    async def job(req):
        got = tools.get(req.match_info["job"])
        return web.json_response(got) if got else bad("No such tool job (the server restarted?).", 404)

    async def stop(req):
        return web.json_response({"stopped": tools.stop(req.match_info["job"])})

    return [("GET", "/api/tools", info), ("POST", "/api/tools/run", run),
            ("GET", "/api/tools/jobs/{job}", job), ("POST", "/api/tools/jobs/{job}/stop", stop)]
