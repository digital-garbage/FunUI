"""The plan compiler: from a project to one frozen job, or to the reasons it cannot be one.

Pure Python with no model and no torch, so it runs on the client and is tested
on its own. Same input, same plan: nothing here reads a clock, a file or a
random number.

What it decides:
* the floor: a model the server has, its files, a prompt and a size. Missing
  floor input is the only thing that refuses a run, and the refusal names it;
* which feature modules take part. A module that cannot act (switched off, not
  installed on the server, nothing to read) is inactive: skipped and said, never
  an error. A module the picked model does not suit is hidden;
* the order. Stations come in their fixed order; inside one, a module that
  writes a value goes before one that reads it, then AFTER and BEFORE apply.
  Two modules writing one value with nothing ordering them is refused, because
  which one wins would be an accident;
* the hook chains, in that same order.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from . import manifest as manifest_mod
from . import blocks, vocab
from .contract import ModelDecl, ModuleDecl
from .kinds import kind_of
from .settings import _applies, check_values

#: Media that shows the model something, so a shot with one of them needs no text (references count too).
#: Carried motion is not one of them: a run may have to skip it.
SHOWS = ("source_image", "last_image")
BASELINE_PROVIDERS = {"attention": "sdpa", "engine": "native", "precision": "bf16"}


@dataclass
class Plan:
    refusals: List[str] = field(default_factory=list)
    steps: List[Tuple[str, str]] = field(default_factory=list)          # (station, module id), in run order
    hooks: Dict[str, List[str]] = field(default_factory=dict)            # hook point -> module ids in chain order
    inactive: List[Tuple[str, str]] = field(default_factory=list)       # (module id, why)
    hidden: List[Tuple[str, str]] = field(default_factory=list)         # (module id, why)
    notes: List[str] = field(default_factory=list)
    settings: Dict[str, Dict[str, Any]] = field(default_factory=dict)  # module id -> resolved values
    providers: Dict[str, str] = field(default_factory=dict)
    manifest: Optional[Dict[str, Any]] = None

    @property
    def ok(self) -> bool:
        return not self.refusals and self.manifest is not None


def _positive_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _floor(project: dict, models: Dict[str, ModelDecl], server: dict, plan: Plan) -> Optional[ModelDecl]:
    """The checks a run cannot do without. Returns the model, or None when there is none to plan with."""
    for key in ("model", "size", "media", "sampling", "providers"):         # the wrong kind of value is refused here, never a crash further down
        if project.get(key) not in (None, "") and not isinstance(project.get(key), dict):
            plan.refusals.append(f"The project's {key} is not in the form FunUI expects.")
            return None
    for role, items in (project.get("media") or {}).items():
        if not isinstance(items, list) or not all(isinstance(m, dict) and isinstance(m.get("sha256"), str) and m["sha256"] for m in items):
            plan.refusals.append(f"The project's {role} media is not in the form FunUI expects.")
            return None
    picked = project.get("model") or {}
    family = picked.get("family")
    model = models.get(family) if isinstance(family, str) else None
    if not family:
        plan.refusals.append("No model is picked.")
        return None
    if model is None:
        plan.refusals.append(f"This FunUI does not know the model family {family!r}.")
        return None
    if family not in (server.get("families") or ()):
        plan.refusals.append(f"The server cannot run {model.title}: it does not have that model family installed.")

    wanted = picked.get("weights")
    if wanted not in (None, "", "stored") and wanted not in (getattr(model, "weights", None) or ()):
        plan.refusals.append(f"{model.title} has no {wanted!r} weight format.")
    mode = picked.get("mode") or "baseline"
    if mode != "baseline" and mode not in model.modes:
        plan.refusals.append(f"{model.title} has no mode {mode!r}.")

    files = picked.get("files") or {}
    for part in model.components:
        entry = files.get(part)
        if (not isinstance(entry, dict) or not entry.get("sha256")) and part not in model.optional:
            plan.refusals.append(f"{model.title} needs {'an' if part[:1] in 'aeiou' else 'a'} {part.replace('_', ' ').replace('vae', 'VAE')} file, and none is picked.")

    needs = model.baseline["needs"]
    prompt = project.get("prompt")
    looks_at = any(items for role, items in (project.get("media") or {}).items() if role in SHOWS or str(role).startswith(("reference_", "guide_")))
    if "prompt" in needs and (not isinstance(prompt, str) or not prompt.strip()) and not looks_at:       # a picture alone may be the point
        plan.refusals.append("The prompt is empty.")
    size = project.get("size") or {}
    for key in ("width", "height", "length"):
        if not _positive_int(size.get(key)):
            plan.refusals.append(f"The project's {key} must be a whole number above 0.")
    media = project.get("media") or {}
    if "picture" in needs and not media.get("source_image"):
        plan.refusals.append(f"{model.title} cannot run without a start picture.")
    if "references" in model.traits:
        given = [kind_of(m.get("name") or "") for role, items in media.items() if str(role).startswith("reference_") for m in items]
        for kind, most in (model.baseline["defaults"].get("references") or {}).items():
            count, word = given.count(kind), {"image": "picture", "video": "clip", "audio": "sound"}[kind]
            if count > most:
                plan.refusals.append(f"{model.title} reads no {word}s as references. Take {'it' if count == 1 else 'them'} out." if not most else
                                     f"{model.title} reads at most {most} {word}s as references in one scene, and this one has {count}. Take {count - most} out.")
    if mode in model.modes:
        for role in model.modes[mode].adds:
            if not media.get(role):
                plan.refusals.append(f"{model.modes[mode].title} needs {role.replace('_', ' ')}, and none is given.")
    return model


def _station_index(station: str) -> int:
    return vocab.STATIONS.index(station)


def _baseline_values(model: ModelDecl, media: dict) -> Dict[str, int]:
    """value -> index of the earliest station whose baseline writes it."""
    made: Dict[str, int] = {}
    for i, station in enumerate(vocab.STATIONS):
        for value in vocab.BASELINE_WRITES[station]:
            if station == "decode" and value not in model.outputs:
                continue
            made.setdefault(value, i)
    if any(media.values()):
        made.setdefault("references", _station_index("prepare"))
    return made


def _choose(project: dict, modules: Sequence[ModuleDecl], model: ModelDecl, server: dict, plan: Plan) -> List[ModuleDecl]:
    traits = set(model.traits)
    installed = set(server.get("modules") or ())
    saved = project.get("settings") or {}
    candidates: List[ModuleDecl] = []
    for decl in sorted(modules, key=lambda d: d.id):
        if not decl.joins_jobs:
            continue
        missing = [t for t in decl.requires if t not in traits]
        if missing:
            plan.hidden.append((decl.id, f"{model.title} does not offer {', '.join(missing)}"))
            continue
        values, problems, notes = check_values(decl.id, decl.settings, saved.get(decl.id))
        plan.notes.extend(notes)
        if decl.switch and not values.get(decl.switch):
            plan.inactive.append((decl.id, "switched off"))      # a wrong value in a module that is off cannot act, so it stops nothing
            continue
        if problems:
            plan.refusals.extend(problems)
            continue
        files = [k for k, spec in decl.settings.items() if spec["type"] == "model" and not spec.get("optional") and _applies(spec, values)]
        if files and not any(values.get(k) for k in files) and decl.switch:      # it is on, so it must not be left out in silence
            plan.refusals.append(f"{decl.title}: no file is picked for {decl.settings[files[0]]['label']}. Pick one, or switch {decl.title} off.")
            continue
        if files and not any(values.get(k) for k in files):
            plan.inactive.append((decl.id, "no file picked"))       # a module that applies files has nothing to read
            continue
        if decl.id not in installed:
            plan.inactive.append((decl.id, "not installed on the server"))
            continue
        blank = [spec["required"] for key, spec in decl.settings.items() if spec.get("required") and _applies(spec, values) and not str(values.get(key) or "").strip()]
        if blank:
            plan.refusals.extend(f"{decl.title}: {why}" for why in blank)
            continue
        empty = [spec for key, spec in decl.settings.items() if spec.get("model_blocks") and _applies(spec, values)
                 and not blocks.parse_blocks(values.get(key), 10_000)[0]]
        if empty:                                               # said now, not after the model was loaded and the prompt read
            plan.refusals.extend(f"{decl.title}: {spec['label']} names no block of the model. Write numbers or ranges, such as {spec['default']}, or switch it off." for spec in empty)
            continue
        plan.settings[decl.id] = values
        candidates.append(decl)

    made = _baseline_values(model, project.get("media") or {})
    # Drop modules that cannot act until nothing changes: one leaving can strand another.
    changed = True
    while changed:
        changed = False
        offered = {name for d in candidates for name in d.provides}
        writes: Dict[str, int] = dict(made)
        for d in candidates:
            for value in d.writes:
                writes[value] = min(writes.get(value, 99), _station_index(d.station))
        for d in list(candidates):
            why = None
            if _uses_now(d, plan.settings[d.id]):
                lacking = [u for u in d.uses if u not in offered]
                if lacking:
                    why = f"needs {', '.join(lacking)}, which no taking-part module offers"
            if why is None:
                here = _station_index(d.station)
                for value in d.reads:
                    if writes.get(value, 99) > here:
                        why = f"nothing gives it {value} by the {d.station} station"
                        break
            if why:
                candidates.remove(d)
                del plan.settings[d.id]
                plan.inactive.append((d.id, why))
                changed = True
    return candidates


def _matches(when: Optional[dict], values: dict) -> bool:
    return all(values.get(k) in (v if isinstance(v, list) else [v]) for k, v in (when or {}).items())


def _uses_now(decl: ModuleDecl, values: dict) -> bool:
    return _matches(decl.uses_when, values)


def _clashes(decls: List[ModuleDecl], plan: Plan) -> None:
    """Two taking-part modules that say they cannot run together: refused here, before anything is loaded."""
    for d in decls:
        for clash in d.clashes:
            other = plan.settings.get(clash["with"])
            if other is not None and _matches(clash.get("when"), plan.settings[d.id]) and _matches(clash.get("with_when"), other):
                plan.refusals.append(clash["say"])


def _order(decls: List[ModuleDecl], plan: Plan) -> List[ModuleDecl]:
    """Run order of every taking-part module: by station, then by data and AFTER/BEFORE inside it."""
    by_id = {d.id: d for d in decls}
    edges: Dict[str, Set[str]] = {d.id: set() for d in decls}    # a -> b: a runs before b

    def add(a: str, b: str):
        edges[a].add(b)

    for d in decls:
        for other in d.after:
            if other in by_id:
                if _station_index(by_id[other].station) > _station_index(d.station):
                    plan.refusals.append(f"{d.title} must run after {by_id[other].title}, which runs at a later station.")
                elif by_id[other].station == d.station:
                    add(other, d.id)
        for other in d.before:
            if other in by_id:
                if _station_index(by_id[other].station) < _station_index(d.station):
                    plan.refusals.append(f"{d.title} must run before {by_id[other].title}, which runs at an earlier station.")
                elif by_id[other].station == d.station:
                    add(d.id, other)

    for station in vocab.STATIONS:
        here = [d for d in decls if d.station == station]
        values = {v for d in here for v in d.writes}
        for value in sorted(values):
            writers = [d for d in here if value in d.writes]
            for w in writers:
                for r in here:
                    if r is not w and value in r.reads and value not in r.writes:
                        add(w.id, r.id)
    # Writers of one value must be ordered by something other than the value itself.
    for station in vocab.STATIONS:
        here = [d for d in decls if d.station == station]
        for value in sorted({v for d in here for v in d.writes}):
            writers = sorted((d for d in here if value in d.writes), key=lambda d: d.id)
            for i, a in enumerate(writers):
                for b in writers[i + 1:]:
                    if not (_reaches(edges, a.id, b.id) or _reaches(edges, b.id, a.id)):
                        plan.refusals.append(
                            f"{a.title} and {b.title} both change {value} at the {station} station, and nothing says "
                            f"which goes first.")

    ordered: List[ModuleDecl] = []
    for station in vocab.STATIONS:
        here = {d.id for d in decls if d.station == station}
        incoming = {m: sum(1 for a in here if m in edges[a]) for m in here}
        ready = sorted(m for m in here if incoming[m] == 0)
        done: List[str] = []
        while ready:
            m = ready.pop(0)
            done.append(m)
            for b in sorted(edges[m] & here):
                incoming[b] -= 1
                if incoming[b] == 0:
                    ready.append(b)
                    ready.sort()
        if len(done) != len(here):
            stuck = sorted(here - set(done))
            plan.refusals.append(f"These modules wait for each other in a circle at the {station} station: "
                                 f"{', '.join(by_id[m].title for m in stuck)}.")
            done.extend(stuck)
        ordered.extend(by_id[m] for m in done)
    return ordered


def _reaches(edges: Dict[str, Set[str]], start: str, goal: str) -> bool:
    seen, todo = set(), [start]
    while todo:
        node = todo.pop()
        if node == goal:
            return True
        if node in seen:
            continue
        seen.add(node)
        todo.extend(edges.get(node, ()))
    return False


def _providers(project: dict, server: dict, plan: Plan) -> None:
    asked = project.get("providers") or {}
    offered = server.get("providers") or {}
    for kind in vocab.PROVIDER_KINDS:
        base = BASELINE_PROVIDERS[kind]
        want = asked.get(kind) or base
        if want != base and want not in (offered.get(kind) or ()):
            plan.notes.append(f"The server has no {want} {kind}; the job uses {base} instead.")
            want = base
        plan.providers[kind] = want


def compile_plan(project: dict, modules: Iterable[ModuleDecl], models: Dict[str, ModelDecl], server: dict) -> Plan:
    """The plan for one job. `plan.ok` tells whether it can be sent; `plan.refusals` says why not."""
    plan = Plan()
    model = _floor(project, models, server, plan)
    if model is None:
        return plan
    chosen = _choose(project, list(modules), model, server, plan)
    _clashes(chosen, plan)
    ordered = _order(chosen, plan)
    plan.steps = [(d.station, d.id) for d in ordered]
    for d in ordered:
        for point in d.hooks:
            plan.hooks.setdefault(point, []).append(d.id)
    _providers(project, server, plan)
    if plan.refusals:
        return plan

    picked = project["model"]
    size = project["size"]
    plan.manifest = {
        "manifest_version": manifest_mod.MANIFEST_VERSION,
        "backend_version": server.get("backend_version") or "",
        "model": {"family": model.family, "mode": picked.get("mode") or "baseline",
                  "files": {part: {"name": picked["files"][part].get("name", ""), "sha256": picked["files"][part]["sha256"]}
                            for part in model.components
                            if part not in model.optional or (picked["files"].get(part) or {}).get("sha256")},
                  **({"text_precision": picked["text_precision"]} if picked.get("text_precision") else {}),
                  **({"weights": picked["weights"]} if picked.get("weights") not in (None, "", "stored") else {})},
        "inputs": {"prompt": project.get("prompt") or "", "negative": project.get("negative") or "",
                   "media": {role: [{"sha256": m["sha256"], "name": m.get("name", ""), **({"carried": True} if m.get("carried") is True else {}),
                                     **{k: m[k] for k in ("at", "strength") if k in m}} for m in items]
                             for role, items in sorted((project.get("media") or {}).items()) if items}},
        "size": {"width": size["width"], "height": size["height"], "length": size["length"],
                 "fps": size.get("fps", model.baseline["defaults"].get("fps", 24))},
        "seed": project.get("seed", 0),
        "sampling": dict(project.get("sampling") or {}),
        "settings": {k: plan.settings[k] for k in sorted(plan.settings)},
        "plan": [{"station": s, "module": m} for s, m in plan.steps],
        "hooks": {k: list(v) for k, v in sorted(plan.hooks.items())},
        "providers": dict(plan.providers),
        "timeline": list(project.get("timeline") or []),
        "outputs": list(project.get("outputs") or list(model.outputs)),
    }
    problems = manifest_mod.check(plan.manifest)
    if problems:
        plan.refusals.extend(problems)
        plan.manifest = None
    return plan
