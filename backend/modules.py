"""Feature modules on the server: finding them, and running the ones a job's plan names.

A feature module is a package under `engine/modules/`. Its `__init__.py` holds the
declaration (contract 2, torch-free, read by the client too); its `server.py` has one
function per station it joins:

    def load(run): ...        # run.settings, run.hooks, run.model, run.ctx, run.note(...)

The model's own run calls `ctx.join(station, model=...)` at each station; the modules the
plan put there run in plan order. Whatever they register lives on the job's RunHooks and
is gone when the job ends.
"""

import importlib
import logging
import pkgutil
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
            log.info("module %s not offered here: %s", decl.id, why)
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

    def note(self, text: str) -> None:
        """A line for the job's log: what the module did, or why it did less than asked. Hooks may note too."""
        self.notes.append(text)
        if self.sink is not None:
            self.sink(text)
        log.info("%s: %s", self.id, text)


class Stations:
    """The job's plan, ready to run station by station."""

    def __init__(self, manifest: dict, installed: Dict[str, Any]):
        self.steps = []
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
            self.titles[module_id] = decl.title
        self.notes: List[str] = []
        self.done: List[str] = []

    def join(self, station: str, ctx, hooks, **values) -> None:
        for at, module_id, fn, settings in self.steps:
            if at != station:
                continue
            title = self.titles.get(module_id, module_id)
            run = ModuleRun(module_id, settings, hooks, ctx, model=values.get("model"),
                            values=values.get("values") if values.get("values") is not None else {},
                            sink=lambda text, title=title: self.notes.append(f"{title}: {text}"))
            try:
                fn(run)
            except (ValueError, FileNotFoundError) as exc:
                from .jobs import JobFailed
                raise JobFailed(str(exc), stage=station, module=module_id) from None
            self.done.append(f"{station}:{module_id}")
