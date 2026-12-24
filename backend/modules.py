"""Feature modules on the server: finding them, and running the ones a job's plan names.

A feature module is a package under `engine/modules/`. Its `__init__.py` holds the
declaration (contract 2, torch-free, read by the client too); its `server.py` has one
function per station it joins:

    def load(run): ...        # run.settings, run.hooks, run.model, run.ctx, run.note(...)

The model's own run calls `ctx.join(station, model=...)` at each station; the modules the
plan put there run in plan order. Whatever they register lives on the job's RunHooks and
is gone when the job ends.
"""

from core import log_policy

import importlib
import logging
import pkgutil
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List

from shared.contract import read, validate

log = logging.getLogger(__name__)

MODULE_PACKAGE = "engine.modules"


UNAVAILABLE: Dict[str, str] = {}        # module id -> why this server cannot run it (an add-on or card it lacks)


def feature_modules() -> Dict[str, Any]:
    """module id -> (declaration, package name) for every feature module whose declaration is valid and that
    joins jobs. A broken module is left out and its reason logged. A module whose server.py has
    `unavailable() -> str | None` and answers a reason is left out too, and the reason kept in UNAVAILABLE."""
    try:
        pkg = importlib.import_module(MODULE_PACKAGE)
    except ImportError:
        return {}
    out = {}
    UNAVAILABLE.clear()
    for info in pkgutil.iter_modules(pkg.__path__):
        name = f"{MODULE_PACKAGE}.{info.name}"
        try:
            decl = validate(read(importlib.import_module(name)), source=name)
        except Exception as exc:                       # noqa: BLE001 -- a broken module is simply absent
            log.warning("module %s left out: %s", name, exc)
            continue
        if not decl.joins_jobs:
            continue
        try:
            check = getattr(importlib.import_module(f"{name}.server"), "unavailable", None)
            why = check() if check else None
        except Exception as exc:                       # noqa: BLE001 -- a check that breaks counts as a reason
            why = f"its server part did not load ({type(exc).__name__}: {exc})"
        if why:
            UNAVAILABLE[decl.id] = why
            log_policy.detail(log, "module %s not offered here: %s", decl.id, why)
            continue
        out[decl.id] = (decl, name)
    return out


@dataclass
class ModuleRun:
    """What one module sees at one station of one job."""

    id: str
    settings: Dict[str, Any]
    hooks: Any
    ctx: Any
    model: Any = None
    values: Dict[str, Any] = field(default_factory=dict)    # the station's job values, which a module may read and set
    notes: List[str] = field(default_factory=list)
    sink: Any = None                                         # where notes go for the job, also from hooks later in the run
    learned: Dict[str, Any] = field(default_factory=dict)    # what the client drew for this run from its ratings
    captures: Any = None                                     # where `capture` goes for the job

    def capture(self, name: str, tensor, finished: bool = False) -> None:
        """Something the client keeps beside this run until it is rated (a learning feature's record of the run).
        Kept only when the job finishes. Small things (a few KB), or a clip latent of a few MB; one over MAX_CAPTURE is
        left out with a note, so a large clip never costs the run. `finished`: a record of the finished clip itself."""
        if self.captures is not None:
            try:
                self.captures.setdefault(self.id, {})[str(name)] = encode_array(tensor)
            except ValueError as exc:
                self.note(f"{name} not kept: {exc}")

    def note(self, text: str) -> None:
        """A line for the job's log: what the module did, or why it did less than asked. Hooks may note too."""
        self.notes.append(text)
        if self.sink is not None:
            self.sink(text)
        if log_policy.generation_report(text):
            log.info("%s: %s", self.id, text)
        elif log_policy.alert(text):
            log.warning("%s: %s", self.id, text)
        else:
            log_policy.detail(log, "%s: %s", self.id, text)


MAX_CAPTURE = 16 << 20         # bytes of one captured array (a banked clip latent is the large one)


def encode_array(tensor) -> dict:
    """A tensor as JSON: {"dtype", "shape", "data": base64 of its little-endian bytes}. Float types other than
    float16/float32 become float32; the client reads it with numpy."""
    import base64
    import numpy as np
    import torch
    t = tensor.detach().cpu()
    if t.dtype not in (torch.float16, torch.float32, torch.int64, torch.int32, torch.uint8, torch.bool):
        t = t.float()
    a = t.contiguous().numpy()
    if a.nbytes > MAX_CAPTURE:
        raise ValueError(f"a capture of {a.nbytes} bytes is more than a run may keep ({MAX_CAPTURE})")
    a = a.astype(a.dtype.newbyteorder("<"), copy=False)
    return {"dtype": a.dtype.str, "shape": list(a.shape), "data": base64.b64encode(a.tobytes()).decode("ascii")}


class Stations:
    """The job's plan, ready to run station by station."""

    def __init__(self, manifest: dict, installed: Dict[str, Any]):
        self.steps = []
        self.idle: Dict[str, Any] = {}               # a module's idle(settings): True when, with these settings, it would change nothing
        self.checks: Dict[str, Any] = {}             # a module's check(settings, plan, model_file): raises ValueError for what cannot run
        self.titles: Dict[str, str] = {}
        settings = manifest.get("settings") or {}
        for step in manifest.get("plan") or []:
            module_id, station = step["module"], step["station"]
            if module_id not in installed:
                raise LookupError(module_id, station)
            decl, package = installed[module_id]
            if decl.station != station:
                raise ValueError(f"The plan puts {decl.title} at the {station} station; it joins at {decl.station}.")
            server = importlib.import_module(f"{package}.server")
            fn = getattr(server, station, None)
            if fn is None:
                raise ValueError(f"{decl.title} has nothing to run at the {station} station.")
            self.steps.append((station, module_id, fn, dict(settings.get(module_id) or {})))
            self.idle[module_id] = getattr(server, "idle", None)
            self.checks[module_id] = getattr(server, "check", None)
            self.titles[module_id] = decl.title
        self.notes: List[str] = []
        self.done: List[str] = []
        self.learned: Dict[str, Any] = dict(manifest.get("learned") or {})
        self.captures: Dict[str, Dict[str, dict]] = {}

    def check(self, model_file) -> None:
        """What only the files can tell, asked before anything is loaded: a module's `check(its settings, {module id: settings}, model_file)`
        raises ValueError when this run cannot work. `model_file(sha)` gives a file's path."""
        plan = {module_id: settings for _at, module_id, _fn, settings in self.steps}
        for station, module_id, _fn, settings in self.steps:
            if self.checks.get(module_id) is None:
                continue
            try:
                self.checks[module_id](settings, plan, model_file)
            except (ValueError, FileNotFoundError) as exc:
                from .jobs import JobFailed
                raise JobFailed(str(exc), stage=station, module=module_id, refused=True) from exc

    def has(self, *stations: str) -> bool:
        """Whether the plan has a module that joins any of these stations."""
        return any(at in stations for at, *_rest in self.steps)

    def enhancements(self):
        """Enabled modules, excluding settings the module declares idle."""
        for _, key, _, settings in self.steps:
            idle = self.idle.get(key)
            try:
                if idle and idle(settings):
                    continue
            except Exception:
                pass
            yield self.titles[key]

    def busy(self, *stations: str) -> bool:
        """Whether a module at these stations would change anything: one that says it is idle with its settings is not counted."""
        for at, module_id, _fn, settings in self.steps:
            if at in stations:
                idle = self.idle.get(module_id)
                try:
                    if idle is not None and idle(settings):
                        continue
                except Exception:  # noqa: BLE001 -- a module that cannot tell is taken as busy
                    pass
                return True
        return False

    def unreached(self) -> list:
        """The "station:module" steps that never ran, leaving out modules that say they are idle with their settings (nothing was lost by skipping them)."""
        out = []
        for at, module_id, _fn, settings in self.steps:
            if f"{at}:{module_id}" in self.done:
                continue
            idle = self.idle.get(module_id)
            try:
                if idle is not None and idle(settings):
                    continue
            except Exception:  # noqa: BLE001 -- a module that cannot tell is taken as needed
                pass
            out.append(f"{at}:{module_id}")
        return out

    def join(self, station: str, ctx, hooks, **values) -> None:
        for at, module_id, fn, settings in self.steps:
            if at != station:
                continue
            title = self.titles.get(module_id, module_id)
            run = ModuleRun(module_id, settings, hooks, ctx, model=values.get("model"),
                            values=values.get("values") if values.get("values") is not None else {},
                            sink=lambda text, title=title: self.notes.append(f"{title}: {text}"),
                            learned=dict(self.learned.get(module_id) or {}), captures=self.captures)
            began = time.monotonic()
            try:
                fn(run)
                if time.monotonic() - began > 2:
                    log.info("%s: took %.0f s (%s)", title, time.monotonic() - began, station)
            except (ValueError, FileNotFoundError) as exc:
                import logging
                from .jobs import JobFailed
                logging.getLogger(__name__).warning("The module %s refused at the %s station: %s", module_id, station, exc, exc_info=True)
                raise JobFailed(str(exc) or f"{type(exc).__name__} with no message", stage=station, module=module_id, refused=True) from exc
            except Exception as exc:  # noqa: BLE001 -- any other crash of a module is named after the module
                from .jobs import Cancelled, JobFailed, Paused, _Stop
                if isinstance(exc, (JobFailed, Cancelled, Paused, _Stop, MemoryError)) or type(exc).__name__ in ("OutOfMemoryError", "OutOfMemory"):
                    raise                         # stops, memory and finished failures keep their own handling
                import logging
                logging.getLogger(__name__).exception("The module %s failed at the %s station", module_id, station)
                raise JobFailed(f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__, stage=station, module=module_id) from exc
            self.done.append(f"{station}:{module_id}")


def module_routes() -> list:
    """The web routes feature modules answer for the app's own screens: (method, "/api/m/<id>/<sub>", handler).
    A module's server.py has `routes() -> (id, [(method, "/sub", async handler(request)), ...])`; the id is the one the
    screen calls it by. A module that cannot run here (`unavailable()`) answers nothing."""
    try:
        pkg = importlib.import_module(MODULE_PACKAGE)
    except ImportError:
        return []
    out = []
    for info in pkgutil.iter_modules(pkg.__path__):
        name = f"{MODULE_PACKAGE}.{info.name}"
        try:
            server = importlib.import_module(f"{name}.server")
            made = getattr(server, "routes", None)
            if made is None or (getattr(server, "unavailable", None) and server.unavailable()):
                continue
            mount, rows = made()
        except ModuleNotFoundError as exc:
            if exc.name == f"{name}.server" or f"'{name}.server'" in str(exc):           # no server part by design (a client-side module): nothing to say
                continue
            log.warning("module %s routes left out: %s", name, exc)
            continue
        except Exception as exc:                       # noqa: BLE001 -- a module without routes just has none
            log.warning("module %s routes left out: %s", name, exc)
            continue
        out.extend((m, f"/api/m/{mount}{sub}", h) for m, sub, h in rows)
    return out
