"""What a module declares (contract version 2), and checking a declaration.

A module announces itself with uppercase names in its `__init__.py`. That file
must import with no torch installed: the client reads it to draw settings, the
server reads it to plan jobs, and only the server imports the module's
`server.py`. Everything here refuses rather than repairs: a wrong declaration
does not load at all, and says why.
"""

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple

from . import vocab
from .settings import SchemaError, defaults, validate_setting, _validate_when

# Read off the module after import. Uppercase because a declaration should be
# legible without running anything.
FIELDS = {
    "contract": "CONTRACT", "id": "ID", "title": "TITLE", "mount": "MOUNT", "side": "SIDE",
    "station": "STATION", "settings": "SETTINGS", "requires": "REQUIRES", "uses": "USES",
    "uses_when": "USES_WHEN", "provides": "PROVIDES", "reads": "READS", "writes": "WRITES",
    "hooks": "HOOKS", "after": "AFTER", "before": "BEFORE", "category": "CATEGORY", "family": "FAMILY",
    "status": "STATUS", "roles": "ROLES", "switch": "SWITCH", "clashes": "CLASHES",
}

CATEGORIES = frozenset({"continuity", "guidance", "conditioning", "sampling", "post", "system", "model"})

_ID = re.compile(r"^[a-z][a-z0-9_]*$")
_OWN_VALUE = re.compile(r"^([a-z][a-z0-9_]*)\.([a-z][a-z0-9_]*)$")


@dataclass(frozen=True)
class ModuleDecl:
    """One feature module's declaration, after checking."""

    id: str
    title: str
    side: str
    station: str = ""                 # empty for a client-only module: it never joins a job
    mount: str = ""
    settings: Dict[str, dict] = field(default_factory=dict)
    requires: Tuple[str, ...] = ()    # model traits
    uses: Tuple[str, ...] = ()        # capabilities asked of other modules
    uses_when: Dict[str, Any] = field(default_factory=dict)
    provides: Tuple[str, ...] = ()    # capability names offered to other modules
    reads: Tuple[str, ...] = ()       # job context values
    writes: Tuple[str, ...] = ()
    hooks: Tuple[str, ...] = ()       # sampler hook points
    after: Tuple[str, ...] = ()       # module ids
    before: Tuple[str, ...] = ()
    category: str = ""
    family: str = ""                  # modules that belong together share one (Taste, Block): the UI folds them into one row
    status: str = "experimental"
    roles: Tuple[str, ...] = ()
    # The bool setting that switches the module on. None: on whenever it can act.
    switch: str = None
    # Other modules it cannot run with: {"with": module id, "when": {own settings}, "with_when": {the other's settings}, "say": what to change}.
    clashes: Tuple[dict, ...] = ()
    source: str = ""

    @property
    def joins_jobs(self) -> bool:
        return self.side in ("server", "both")

    def defaults(self) -> Dict[str, Any]:
        return defaults(self.settings)

    def to_public(self) -> dict:
        """What the client and the API see: plain data, no callables."""
        return {
            "id": self.id, "title": self.title, "side": self.side, "station": self.station,
            "mount": self.mount, "settings": self.settings, "requires": list(self.requires),
            "uses": list(self.uses), "uses_when": dict(self.uses_when), "provides": list(self.provides),
            "reads": list(self.reads), "writes": list(self.writes), "hooks": list(self.hooks),
            "after": list(self.after), "before": list(self.before), "category": self.category, "family": self.family,
            "status": self.status, "roles": list(self.roles), "switch": self.switch,
            "clashes": [dict(c) for c in self.clashes],
        }


def _names(announcement: dict, key: str, module_id: str) -> Tuple[str, ...]:
    value = announcement.get(key)
    if value is None:
        return ()
    if isinstance(value, str) or not isinstance(value, (list, tuple)):
        raise SchemaError(f"module {module_id!r}'s {key} must be a list of names.")
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise SchemaError(f"module {module_id!r}'s {key} must contain names.")
    if len(set(value)) != len(value):
        raise SchemaError(f"module {module_id!r}'s {key} names something twice.")
    return tuple(value)


def _check_values(names: Tuple[str, ...], key: str, module_id: str) -> None:
    for name in names:
        own = _OWN_VALUE.match(name)
        if name in vocab.VALUES or own:
            continue
        raise SchemaError(
            f"module {module_id!r}'s {key} names {name!r}, which is no job value. Known: "
            f"{', '.join(sorted(vocab.VALUES))}, or '<module id>.<name>' for a value of a module's own.")


def validate(announcement: Dict[str, Any], source: str = "") -> ModuleDecl:
    """A checked ModuleDecl, or SchemaError naming what is wrong."""
    where = source or "?"
    version = announcement.get("contract")
    if version != vocab.CONTRACT_VERSION:
        raise SchemaError(
            f"module {where} declares contract {version!r}; this FunUI reads contract "
            f"{vocab.CONTRACT_VERSION} only. An older declaration is refused, never guessed at.")

    module_id = announcement.get("id")
    if not isinstance(module_id, str) or not _ID.match(module_id):
        raise SchemaError(f"module {where} needs an id of lowercase letters, digits and underscores.")
    title = announcement.get("title")
    if not isinstance(title, str) or not title.strip():
        raise SchemaError(f"module {module_id!r} has no title.")

    side = announcement.get("side")
    if side not in vocab.SIDES:
        raise SchemaError(f"module {module_id!r} must say where it runs: SIDE is one of {', '.join(vocab.SIDES)}.")

    station = announcement.get("station") or ""
    if side == "client":
        if station:
            raise SchemaError(f"module {module_id!r} runs on the client, so it joins no station.")
    elif station not in vocab.STATIONS:
        raise SchemaError(
            f"module {module_id!r} joins jobs, so it needs a STATION: one of {', '.join(vocab.STATIONS)}.")

    raw = announcement.get("settings") or {}
    if not isinstance(raw, dict):
        raise SchemaError(f"module {module_id!r} has a settings block that is not a dict.")
    settings = {key: validate_setting(key, spec, raw) for key, spec in raw.items()}

    mount = announcement.get("mount") or ""
    if not isinstance(mount, str):
        raise SchemaError(f"module {module_id!r}'s mount must be a string.")
    if settings and not mount.strip():
        raise SchemaError(f"module {module_id!r} has settings to show but no mount.")

    switch = announcement.get("switch")
    if switch is not None and (switch not in settings or settings[switch]["type"] != "bool"):
        raise SchemaError(f"module {module_id!r}'s SWITCH must name one of its own bool settings.")

    category = announcement.get("category") or ""
    if category and category not in CATEGORIES:
        raise SchemaError(f"module {module_id!r} has unknown category {category!r}.")
    family = announcement.get("family") or ""
    if not isinstance(family, str):
        raise SchemaError(f"module {module_id!r} has a FAMILY that is not text.")
    status = announcement.get("status", "experimental")
    if status not in vocab.STATUSES:
        raise SchemaError(f"module {module_id!r} has unknown status {status!r}.")

    reads = _names(announcement, "reads", module_id)
    writes = _names(announcement, "writes", module_id)
    hooks = _names(announcement, "hooks", module_id)
    if side == "client" and (reads or writes or hooks):
        raise SchemaError(f"module {module_id!r} runs on the client, so it reads, writes and hooks nothing in a job.")
    _check_values(reads, "reads", module_id)
    _check_values(writes, "writes", module_id)
    for name in writes:
        own = _OWN_VALUE.match(name)
        if own and own.group(1) != module_id:
            raise SchemaError(f"module {module_id!r} writes {name!r}, a value that belongs to module {own.group(1)!r}.")
    for name in hooks:
        if name not in vocab.HOOK_POINTS:
            raise SchemaError(
                f"module {module_id!r} hooks {name!r}, which is no hook point. Known: {', '.join(sorted(vocab.HOOK_POINTS))}.")

    after = _names(announcement, "after", module_id)
    before = _names(announcement, "before", module_id)
    if module_id in after or module_id in before:
        raise SchemaError(f"module {module_id!r} orders itself against itself.")

    provides = announcement.get("provides") or {}
    if isinstance(provides, dict):
        provided = tuple(provides)
    else:
        provided = _names(announcement, "provides", module_id)

    uses_when = announcement.get("uses_when")
    if uses_when:                                      # {} is what to_public() gives for none
        _validate_when(uses_when, f"module {module_id!r}'s uses_when", raw, "")

    clashes = announcement.get("clashes") or ()
    for clash in clashes:
        if not isinstance(clash, dict) or not isinstance(clash.get("say"), str) or not _ID.match(str(clash.get("with") or "")):
            raise SchemaError(f"module {module_id!r}'s CLASHES need the other module's id (with) and what to change (say).")
        if clash.get("when"):
            _validate_when(clash["when"], f"module {module_id!r}'s clash with {clash['with']!r}", raw, "")

    return ModuleDecl(
        id=module_id, title=title, side=side, station=station, mount=mount, settings=settings,
        requires=_names(announcement, "requires", module_id), uses=_names(announcement, "uses", module_id),
        uses_when=dict(uses_when or {}), provides=provided, reads=reads, writes=writes, hooks=hooks,
        after=after, before=before, category=category, family=family.strip(), status=status,
        roles=_names(announcement, "roles", module_id), switch=switch, source=source,
        clashes=tuple(clashes),
    )


def read(module) -> Dict[str, Any]:
    """The declaration a Python module object announces, as a plain dict for `validate`."""
    return {key: getattr(module, attr) for key, attr in FIELDS.items() if hasattr(module, attr)}


# --- model modules ------------------------------------------------------------------------------

@dataclass(frozen=True)
class ModeDecl:
    """One generation mode a model offers on top of its baseline (I2V, R2V, ...)."""

    id: str
    title: str
    adds: Tuple[str, ...] = ()        # input roles this mode needs on top of the baseline
    optional: Tuple[str, ...] = ()    # input roles it can use but does not need


@dataclass(frozen=True)
class ModelDecl:
    """A model family's declaration: its baseline, its modes, its parts."""

    family: str
    title: str
    traits: Tuple[str, ...]
    components: Tuple[str, ...]       # denoiser, text_encoder, vae, audio_vae, ...
    outputs: Tuple[str, ...]          # which of video, audio, picture it makes
    baseline: Dict[str, Any]          # needs + defaults of the minimum valid run
    modes: Dict[str, ModeDecl] = field(default_factory=dict)
    weights: Tuple[str, ...] = ()     # the weight formats its loader can make at load (besides "stored"); none declared means stored only
    source: str = ""
    optional: Tuple[str, ...] = ()    # components a run may go without (another of its files carries them)

    def to_public(self) -> dict:
        return {
            "family": self.family, "title": self.title, "traits": list(self.traits),
            "components": list(self.components), "optional": list(self.optional), "outputs": list(self.outputs),
            "baseline": dict(self.baseline), "weights": list(self.weights),
            "modes": {k: {"title": m.title, "adds": list(m.adds), "optional": list(m.optional)}
                      for k, m in self.modes.items()},
        }


# What a baseline may say it needs. The floor for every model in scope is a prompt and
# an empty latent of the project's size; a model that cannot run without a picture says so.
BASELINE_NEEDS = frozenset({"prompt", "size", "length", "picture"})
OUTPUTS = frozenset({"video", "audio", "picture"})


def validate_model(announcement: Dict[str, Any], source: str = "") -> ModelDecl:
    """A checked ModelDecl, or SchemaError naming what is wrong."""
    where = source or "?"
    if announcement.get("contract") != vocab.CONTRACT_VERSION:
        raise SchemaError(f"model module {where} must declare contract {vocab.CONTRACT_VERSION}.")
    family = announcement.get("family")
    if not isinstance(family, str) or not _ID.match(family):
        raise SchemaError(f"model module {where} needs a FAMILY of lowercase letters, digits and underscores.")
    title = announcement.get("title")
    if not isinstance(title, str) or not title.strip():
        raise SchemaError(f"model {family!r} has no title.")

    traits = _names(announcement, "traits", family)
    components = _names(announcement, "components", family)
    if "denoiser" not in components:
        raise SchemaError(f"model {family!r} lists no denoiser among its components.")
    optional = _names(announcement, "optional", family) if announcement.get("optional") else ()
    if "denoiser" in optional or set(optional) - set(components):
        raise SchemaError(f"model {family!r} marks as optional what is not one of its other components.")
    outputs = _names(announcement, "outputs", family)
    if not outputs or any(o not in OUTPUTS for o in outputs):
        raise SchemaError(f"model {family!r}'s outputs must be some of {', '.join(sorted(OUTPUTS))}.")

    baseline = announcement.get("baseline")
    if not isinstance(baseline, dict) or not isinstance(baseline.get("needs"), (list, tuple)):
        raise SchemaError(f"model {family!r} needs a BASELINE with a list of what its minimum run needs.")
    unknown = [n for n in baseline["needs"] if n not in BASELINE_NEEDS]
    if unknown:
        raise SchemaError(f"model {family!r}'s baseline needs {unknown}, which FunUI does not know.")
    defaults_ = baseline.get("defaults", {})
    if not isinstance(defaults_, dict):
        raise SchemaError(f"model {family!r}'s baseline defaults must be a dict.")

    modes = {}
    for mode_id, spec in (announcement.get("modes") or {}).items():
        if not isinstance(mode_id, str) or not _ID.match(mode_id) or mode_id == "baseline":
            raise SchemaError(f"model {family!r} has a mode with a bad id {mode_id!r}.")
        if not isinstance(spec, dict) or not isinstance(spec.get("title"), str):
            raise SchemaError(f"model {family!r}'s mode {mode_id!r} needs a title.")
        modes[mode_id] = ModeDecl(
            id=mode_id, title=spec["title"],
            adds=_names(spec, "adds", f"{family}.{mode_id}"),
            optional=_names(spec, "optional", f"{family}.{mode_id}"))

    return ModelDecl(
        family=family, title=title, traits=traits, components=components, outputs=outputs,
        baseline={"needs": list(baseline["needs"]), "defaults": dict(defaults_)},
        modes=modes, weights=tuple(w for w in _names(announcement, "weights", family) if w != "stored"), source=source, optional=optional)


MODEL_FIELDS = {
    "contract": "CONTRACT", "family": "FAMILY", "title": "TITLE", "traits": "TRAITS",
    "components": "COMPONENTS", "outputs": "OUTPUTS", "baseline": "BASELINE", "modes": "MODES", "weights": "WEIGHTS", "optional": "OPTIONAL",
}


def read_model(module) -> Dict[str, Any]:
    return {key: getattr(module, attr) for key, attr in MODEL_FIELDS.items() if hasattr(module, attr)}
