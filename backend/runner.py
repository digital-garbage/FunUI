"""From a frozen job to its results: pick the model family, give it a job context, turn failures into reasons.

The model module owns its baseline run; this file only hands it the server's
services (memory, model files, the asset store, progress, cancel) and keeps the
promises every job gets: out of memory, NaN or a missing file is a job error with
a plain sentence, never a crash of the server.
"""

from core import log_policy, nvidia

import errno
import importlib
import sys
import logging
import os
import pkgutil
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List

import torch

from shared.contract import read_model, validate_model

from . import attention
from .hooks import RunHooks
from .jobs import Cancelled, Job, JobFailed, Paused, RunControl, _Stop
from .memory import Memory, OutOfMemory, resolve_device
from .modules import Stations, feature_modules

log = logging.getLogger(__name__)

MODEL_PACKAGE = "engine.models"


def model_families() -> Dict[str, Any]:
    """family -> (declaration, package name) for every model module whose declaration is valid."""
    pkg = importlib.import_module(MODEL_PACKAGE)
    out = {}
    for info in pkgutil.iter_modules(pkg.__path__):
        name = f"{MODEL_PACKAGE}.{info.name}"
        try:
            decl = validate_model(read_model(importlib.import_module(name)), source=name)
        except Exception:
            continue                      # a broken model module is simply absent
        out[decl.family] = (decl, name)
    return out


class ModelCache:
    """Loaded models, newest last. Past `limit`, the oldest is dropped and its parts leave the memory manager,
    so switching between many checkpoints never grows host memory without end."""

    def __init__(self, memory: Memory, limit: int = 1):
        self.memory, self.limit = memory, max(1, limit)
        self.items: Dict[Any, Any] = {}
        self.parts: Dict[Any, List[str]] = {}
        self.touched: set = set()                       # the keys the current job asked for
        self.serving = False                            # between begin() and trim(): what the job asked for is not dropped for the next thing it asks for

    def get(self, key):
        if key in self.items:
            self.items[key] = self.items.pop(key)       # most recently used goes last
            self.touched.add(key)
            return self.items[key]
        self._make_room()                                # a different model is about to load: the old one goes first, from the card and the host alike
        return None

    def _make_room(self) -> None:
        while len(self.items) >= self.limit:
            old = next((k for k in self.items if not (self.serving and k in self.touched)), None)
            if old is None:                             # everything here belongs to the running job, which still needs it
                break
            self.discard(old)
            if old in self.items:                       # still in use: it cannot go now
                break

    def add(self, key, model, parts: Dict[str, torch.nn.Module], stream: Dict[str, str] = None) -> Dict[str, str]:
        """Register the model's parts (all or none) and keep it. Returns part name -> memory name."""
        self._make_room()
        names, done = {}, []
        try:
            for name, module in parts.items():
                full = f"{name}:{abs(hash(key)) % 10**12}"
                self.memory.register(full, module, stream=(stream or {}).get(name, ""))
                done.append(full)
                names[name] = full
        except Exception:
            for full in done:
                self.memory.forget(full)
            raise
        self.items[key], self.parts[key] = (model, names), done
        self.touched.add(key)
        return names

    def begin(self) -> None:
        self.touched, self.serving = set(), True

    def keep_only_for(self, modules, known) -> None:
        """At the start of a request: a part whose module is not in this request is not needed and goes now. A part is named by a key
        that holds its module's id (any place in it); `known` is every module id there is."""
        for key in list(self.items):
            owner = next((x for x in (key if isinstance(key, tuple) else (key,)) if isinstance(x, str) and x in known), None)
            if owner is not None and owner not in modules:
                self.discard(key)

    def trim(self) -> None:
        """What the job that just ended did not ask for is not kept: it is not needed now and nothing says the next one will."""
        self.serving = False
        for key in [k for k in self.items if k not in self.touched]:
            self.discard(key)

    def discard(self, key) -> None:
        if any(getattr(getattr(self.memory, "parts", {}).get(full), "users", 0) for full in self.parts.get(key, [])):
            log.warning("%s is in use and stays for now", key)       # all or nothing: a model with some parts gone is worse than one still here
            return
        item = self.items.pop(key, None)
        kept = []
        for full in self.parts.pop(key, []):
            try:
                self.memory.discard(full)          # freed where it stands: no copy to the host on the way out
            except Exception:
                log.warning("could not let go of %s", full, exc_info=True)
                kept.append(full)
        if kept:                                    # a part still in use stays known, so a later add of the same key does not collide
            self.items[key], self.parts[key] = item, kept
        import gc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


@dataclass
class JobContext:
    job_id: str
    memory: Memory
    device: torch.device
    dtype: torch.dtype
    control: RunControl
    library: Any
    assets: Any
    cache: Any = None
    hooks: Any = field(default_factory=RunHooks)
    stations: Any = None
    model: Any = None                      # the model's declaration: what it makes and takes
    extras: Any = None                     # loaded extra parts a module brings (a decode-only VAE), apart from the model

    def extra(self, key, load, parts_of):
        """A part a module loads beside the model, kept between jobs: `load()` makes it, `parts_of(obj)` names its
        modules for the memory manager. Returns (obj, {part: memory name})."""
        hit = self.extras.get(key)
        if hit is None:
            obj = load()
            return obj, self.extras.add(key, obj, parts_of(obj))
        return hit

    def say(self, text: str) -> None:
        """A line for the backend's own log: where this job is."""
        log.info("job %s: %s", self.job_id[:8], text)

    def note(self, source: str, text: str) -> None:
        """A line for the job's log from the model's own run."""
        if log_policy.alert(text):                                    # a problem is in the backend's own log too, with or without --xverbose
            log.warning("job %s: %s: %s", self.job_id[:8], source, text)
        if self.stations is not None:
            self.stations.notes.append(f"{source}: {text}")

    def join(self, station: str, **values) -> None:
        """The model's run reached `station`: the plan's modules for it run now, in plan order."""
        if station in ("load", "prepare", "decode", "post", "save"):
            self.control.progress(0, 0, station)
        if self.stations is not None:
            self.stations.join(station, self, self.hooks, **values)
        mark = getattr(self.control, "mark", None)
        if station == "sample" and mark is not None:
            mark(station)                                    # after its modules are set up: the first step's time is the step's own

    def model_file(self, sha: str):
        try:
            return self.library.find(sha)
        except FileNotFoundError as exc:
            raise JobFailed(str(exc), stage="load") from None

    def check_cancel(self) -> None:
        self.control.check_cancel()

    def progress(self, done: int, total: int, stage: str = "sample") -> None:
        self.control.progress(done, total, stage)

    def briefing(self, question) -> None:
        self.control.briefing(question)

    def partial(self, data: bytes, kind: str, frames: int, total: int, part: bool = False) -> str:
        """More of a result the run is still making, stored and announced to the app. A longer version replaces the shorter one (which is
        dropped); a part is one more piece of the whole, kept until the run ends, and the app joins the pieces."""
        sha = self.when_room(lambda: self.assets.put(data, kind))
        self.assets.note_piece(sha)
        older = self.control.partial(kind, sha, frames, total, part=part)
        if older:
            self.assets.discard(older)
            self.assets.settle_pieces([older])
        return sha

    def save(self, data: bytes, kind: str) -> str:
        return self.when_room(lambda: self.assets.put(data, kind))

    ROOM_WAIT = 10.0                       # seconds between tries while the disk is full

    def when_room(self, make):
        """`make()`, tried again while this computer's disk is full: a finished result took minutes of the card, so it is held in memory until
        there is room for it. The page says so, and Stop ends the wait."""
        waited = False
        while True:
            try:
                out = make()
            except (OSError, ValueError) as exc:               # ffmpeg has only words for it
                if getattr(exc, "errno", None) not in (errno.ENOSPC, errno.EDQUOT) and not any(os.strerror(c) in str(exc) for c in (errno.ENOSPC, errno.EDQUOT)):
                    raise
                if not waited:
                    log.warning("job %s: the disk of this computer is full. The result waits in memory: free some room and it is saved, or press Stop.", self.job_id[:8])
                waited = True
                self.control.progress(0, 0, "disk_full")
                until = time.monotonic() + self.ROOM_WAIT
                while time.monotonic() < until:
                    self.control.check_cancel()
                    time.sleep(min(0.25, self.ROOM_WAIT))
                continue
            if waited:
                self.control.progress(0, 0, "save")
            return out


PRECISIONS = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


def let_go(exc: BaseException) -> None:
    """An error keeps every local of the frames it passed through for as long as it is kept: after an out-of-memory these are the
    run's latents and activations, tens of GB that the next run then finds missing on the card. Empty the frames and collect."""
    import gc
    import traceback
    tb = exc.__traceback__
    if tb is not None:
        try:
            traceback.clear_frames(tb)
        except Exception:                      # noqa: BLE001 -- a frame still running cannot be cleared; the rest are
            pass
    exc.__traceback__ = None
    exc.__context__ = exc.__cause__ = None
    gc.collect()


class Runner:
    def __init__(self, library, assets, device: str = "auto"):
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = resolve_device(device)
        if self.device.type == "cuda":                 # fp32 matmuls (the output heads, norms) run on tensor cores, as ComfyUI lets them
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        self.memory = Memory(device=str(self.device))
        self.memory.settle_headroom = 8 << 30        # a part that fits on the card beside this much room for the others' work makes the card its home
        self.library, self.assets = library, assets
        self.families = model_families()
        self.modules = feature_modules()
        self.cache = ModelCache(self.memory, limit=1)
        self.extras = ModelCache(self.memory, limit=2)
        self.exclusive = threading.RLock()             # a generation job and a training run never share the card: each holds this while it works

    def dtype(self, manifest) -> torch.dtype:
        if self.device.type == "cpu":
            return torch.float32           # the CPU path stays in float32 (half precision there is slow and lossy)
        return PRECISIONS.get((manifest.get("providers") or {}).get("precision", "bf16"), torch.bfloat16)

    def _open_learned(self, manifest: dict) -> dict:
        """Big things the client drew from its ratings arrive as files named by content ({"asset": sha}); read them back in."""
        import json
        learned = manifest.get("learned") or {}
        if not isinstance(learned, dict) or not all(isinstance(got, dict) for got in learned.values()):
            raise ValueError("The job's learned block is not in the form FunUI expects.")
        if not any(isinstance(v, dict) and set(v) == {"asset"} for got in learned.values() for v in got.values()):
            return manifest
        opened = {}
        for module, got in learned.items():
            opened[module] = {}
            for key, value in got.items():
                if isinstance(value, dict) and set(value) == {"asset"}:
                    if not self.assets.has(value["asset"]):
                        raise JobFailed("The clips this run was sent with are no longer on the backend. Send the run again.", stage="load")
                    value = json.loads(self.assets.path(value["asset"]).read_bytes())
                opened[module][key] = value
        return {**manifest, "learned": opened}

    def missing_assets(self, manifest) -> List[str]:
        out = []
        for items in (manifest.get("inputs", {}).get("media") or {}).values():
            for item in items:
                if not self.assets.has(item["sha256"]):
                    out.append(item["sha256"])
        return out

    def __call__(self, job: Job, control: RunControl) -> Dict[str, List[str]]:
        results = None
        try:
            results = self._call(job, control)
            return results
        except (Cancelled, Paused, _Stop):
            raise
        except Exception as exc:
            parts = list((job.partial or {}).get("parts") or [])      # a streamed video: the chunks already made and watched stay the person's
            if not parts:
                raise
            failure = exc if isinstance(exc, JobFailed) else JobFailed(f"{type(exc).__name__}: {exc}")
            failure.results = results = {"video_parts": parts}
            if failure is exc:
                raise
            raise failure from exc
        finally:
            held = job.partial or {}
            kept = {sha for shas in (results or {}).values() for sha in shas}        # the parts of a video the app joins itself are the result
            pieces = [sha for sha in (held.get("sha"), *(held.get("parts") or [])) if sha]
            for older in pieces:         # a growing result's last version and its parts: the finished job holds the whole one (or none)
                if older not in kept:
                    self.assets.discard(older)
            self.assets.settle_pieces(pieces)

    def _take_the_card(self, job, control, stations) -> None:
        """Take the card's turn (the caller then holds it once more with its own `with`, and gives this one back). When another run or a clip tool
        (upscale, interpolation) holds it, say so in the log and on the run's notes, and wait in short turns so Stop still works."""
        if self.exclusive.acquire(blocking=False):
            return
        waited = time.monotonic()
        log.info("job %s: waiting for the card, which another run or a clip tool (upscale, interpolation) is using", job.id[:8])
        control.progress(0, 0, stage="card")                  # the page says why nothing happens yet
        while not self.exclusive.acquire(timeout=0.5):
            control.check_cancel()
        took = time.monotonic() - waited
        stations.notes.append(f"Waited {took:.0f} s for the card, which another run or a clip tool was using.")
        log.info("job %s: the card is free after %.0f s", job.id[:8], took)

    def _call(self, job: Job, control: RunControl) -> Dict[str, List[str]]:
        manifest = job.manifest
        family = manifest["model"]["family"]
        if family not in self.families:
            raise JobFailed(f"This server cannot run the model family {family!r}.", stage="load")
        try:
            plan = self._open_learned(manifest)
            stations = Stations(plan, self.modules)
        except LookupError as exc:
            module, station = exc.args
            raise JobFailed(f"The module {module} is not on this server.", stage=station, module=module) from None
        except ValueError as exc:
            raise JobFailed(str(exc), stage="load") from None
        missing = self.missing_assets(manifest)
        if missing:
            raise JobFailed(f"{len(missing)} input file(s) never reached the server.", stage="prepare")
        model_decl, package = self.families[family]
        model_server = importlib.import_module(f"{package}.server")
        if not log_policy.xverbose:
            enabled = ", ".join(dict.fromkeys(stations.enhancements()))
            if enabled:
                log.info("job %s: enhancements: %s", job.id[:8], enabled)
        asked = (manifest.get("providers") or {}).get("attention") or "sdpa"
        attention_provider = asked if asked in attention.available(self.device) else "sdpa"
        if attention_provider != asked:
            log.info("job %s: attention %s is not available on this card, using PyTorch's", job.id[:8], asked)
        dtype = self.dtype(manifest)

        def start_attempt(stations):
            ctx = JobContext(job.id, self.memory, self.device, dtype, control, self.library, self.assets, self.cache,
                             stations=stations, extras=self.extras, model=model_decl)
            ctx.hooks.state.device, ctx.hooks.state.dtype = self.device, dtype
            ctx.hooks.state.attention = attention_provider
            return ctx

        ctx = start_attempt(stations)
        stations.check(ctx.model_file)
        try:
            self._take_the_card(job, control, stations)
            with self.exclusive, torch.inference_mode():
                self.exclusive.release()                              # the turn taken above; the with-block holds its own
                nvidia.let_go()
                requested = {m for _at, m, *_rest in stations.steps}
                self.extras.keep_only_for(requested, set(self.modules))
                for module_id, (_decl, package) in self.modules.items():            # what a module kept between runs goes when this request does not use it
                    if module_id not in requested:
                        gone = getattr(sys.modules.get(f"{package}.server"), "release", None)
                        if callable(gone):
                            gone()
                self.extras.begin()
                self.memory.new_job()                  # inside the lock: a queued job must not reset the report of a training run that holds the card
                before_attempt = list(stations.notes)
                try:
                    control.progress(0, 0, "load")
                    results = model_server.run(manifest, ctx)
                except torch.OutOfMemoryError as exc:
                    # Clear the failed attempt's hooks before freeing memory or preparing the model again.
                    ctx.hooks.close()
                    let_go(exc)
                    self.memory.release_all()
                    killed = self.memory.kill()
                    freed = self.memory._yield() or killed
                    moved = self.memory.unsettle_idle()           # parts that sit on the card with no work left give it back
                    if not (freed or moved):
                        raise
                    log.warning("out of memory: %s, running again", "the enhancer was stopped" if freed else "idle parts went back to the host")
                    stations = Stations(plan, self.modules)
                    stations.notes.extend(before_attempt)
                    ctx = start_attempt(stations)
                    again = ("The card ran out of memory: " + ("the enhancer was stopped" if freed else "parts that were not working went back to the host")
                             + " and the run went again.")
                    log.warning("job %s: %s", job.id[:8], again)
                    stations.notes.append(again)
                    for sha in control.begin_again():
                        self.assets.discard(sha)
                    control.progress(0, 0, "load")
                    results = model_server.run(manifest, ctx)
            skipped = stations.unreached()
            if skipped:
                station, module = skipped[0].split(":")
                raise JobFailed(f"{self.families[family][0].title} never reached the {station} station, so the module "
                                f"{module} could not run.", stage=station)           # the model family failed it, not the module
            if "sample:attention_steering" in stations.done and not any(
                    log_policy.steering_report(n.partition(": ")[2]) for n in stations.notes):
                message = "Steering unconfirmed, final sampling callback missing. No rating captured."
                stations.notes.append(f"Attention steering: {message}")
                log.info("attention_steering: %s", message)
            job.captures = dict(stations.captures)       # only a finished run is something a rating can teach from
        except (JobFailed, Cancelled):
            raise
        except OutOfMemory as exc:
            raise JobFailed(str(exc), stage="load") from None
        except torch.OutOfMemoryError as exc:
            let_go(exc)                         # the failed run's pictures and latents must not stay alive in the error's frames
            self.memory.kill()                  # whatever happens next, the enhancer does not keep holding the card
            self.memory.release_all()
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            log.warning("out of memory: %s", str(exc).splitlines()[0] if str(exc) else exc)
            elsewhere = ""
            try:
                if self.device.type == "cuda":
                    free, total = torch.cuda.mem_get_info(self.device)
                    mine = torch.cuda.memory_reserved(self.device)
                    used = total - free
                    others = 0
                    try:
                        import pynvml
                        pynvml.nvmlInit()
                        handle = pynvml.nvmlDeviceGetHandleByIndex(self.device.index or 0)
                        procs = pynvml.nvmlDeviceGetComputeRunningProcesses(handle)
                        others = sum(int(p.usedGpuMemory or 0) for p in procs if p.pid != os.getpid())
                    except Exception:             # noqa: BLE001 -- without NVML only the split inside this process is known
                        others = 0
                    inside = max(0, used - mine - others) / 2 ** 30 - 0.6          # ~0.6 GiB is this process's own context
                    if inside > 2.0:
                        elsewhere += f" About {inside:.0f} GiB of the card is held inside this backend but outside PyTorch's own memory, most likely a loaded enhancer model."
                    if others / 2 ** 30 > 2.0:
                        elsewhere += f" About {others / 2 ** 30:.0f} GiB is held by other programs (see nvidia-smi)."
            except Exception:                     # noqa: BLE001 -- the hint is optional
                pass
            import re
            named = re.search(r"GPU (\d+) has a total capacity", str(exc))       # the card that ran out (several cards can share a job)
            where = f"cuda:{named.group(1)}" if named else self.device
            raise JobFailed(f"The {where} ran out of memory during the run. Try a smaller size or fewer frames.{elsewhere}",
                            stage=getattr(control, "stage", "") or "sample") from None
        except FloatingPointError as exc:
            raise JobFailed(str(exc), stage="sample") from None
        except ValueError as exc:
            raise JobFailed(str(exc), stage="prepare") from None
        finally:
            ctx.hooks.close()
            try:
                self.extras.trim()                      # a part a module loaded beside the model stays only while runs keep asking for it
            except Exception:                           # noqa: BLE001 -- freeing must never hide the run's own result
                log.warning("could not trim the loaded extras", exc_info=True)
            job.memory = self.memory.report.to_dict()
            job.notes = list(stations.notes)
        return results
