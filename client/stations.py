"""The pipeline the app shows, made of the picked model's stations instead of ComfyUI nodes.

A model's floor is a short fixed list: the model and its files, the prompt, the
size, the sampling. Stations cannot be removed; features are added on top: each
feature module the backend has, and the model can use, gets a card of its own
(LoRA, ...), drawn from the module's declared settings. Each station is drawn by the app like any other
slot: an id, a group, a form, and roles that tell the main window which of its
fields are the prompt, the size, the seed.

`plan()` turns what the stations hold into one frozen job request (a manifest)
with the shared compiler, or into the reasons it cannot be one. Pure Python,
no torch, nothing read from disk: the backend's capabilities come in as a dict.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from shared import compiler

from . import catalog
from shared.contract import ModelDecl, ModuleDecl, SchemaError, validate, validate_model

MODEL, PROMPT, SIZE, SAMPLING = "FunUI Model", "FunUI Prompt", "FunUI Size", "FunUI Sampling"
TASTE = "FunUI Taste"
REFERENCE = "FunUI Reference"      # one numbered reference (picture, clip or sound) a shot reads (the roles assets.reference_1 ... 9)
FIRST = "FunUI First Frame"          # the picture a clip starts with (role assets.first_frame; the model reads it as its start picture)
LAST = "FunUI Last Frame"            # the picture a clip ends on (role assets.last_frame)
GUIDE = "FunUI Guide Frame"          # a picture a clip passes through, with its time and strength (the roles assets.guide_1 ... 8)
GUIDES = 8
START = "FunUI Start Picture"       # where a shot's own start picture goes (the role assets.source_image)
MODULE = "FunUI Module "          # + module id: the card of one feature module
SETTINGS = "FunUI Settings"        # holds the settings of every feature that lives in the Engine and Sampler menus, as one JSON tree
# Modules the screens already know by a node name of their own (the Enhance panel, the Chat tab and the Helper look for it).
NODE_NAMES = {"prompt_enhancer": "FunUIEnhancePrompt"}


#: The names the screens call the backend's modules by (a gate: a screen shows only when its module is there).
UI_IDS = {"prompt_enhancer": "conditioning_prompt_enhancer", "shot_camera": "conditioning_shot_camera"}

# Leave these declarations available for reading saved settings and testing the
# modules separately. The editor does not offer them or put them in new jobs.
HIDDEN_MODIFIERS = frozenset({
    "attention_bandit", "attention_temperature", "block_map", "phrase_probe",
    "q_steer", "reins", "prompt_alternatives", "prompt_nudge",
    "negative_erase", "score_slider",
    "token_merge", "momentum", "velocity_bias", "stas", "dynashift", "run_meter", "alg", "prompt_markup",
    "turbo_sampler", "noise_merge", "sharpen", "output_guidance", "explore_first_step",
    "echoshift", "decisiveness", "late_branch",
})


def is_station(decl) -> bool:
    """A module that is a real station (a loader or a screen's own node) gets a card; every other feature lives in the menus."""
    return decl.mount.startswith("station.") or decl.id in NODE_NAMES


def _spec_for_screens(spec: dict, caps: dict) -> dict:
    """One declared setting in the shape the menus draw. A model-file setting is a pick over the backend's files; its value is the file's sha256."""
    out = dict(spec)
    if spec["type"] == "model":
        files = [f for f in _model_files(spec["kind"], caps, spec.get("fits", "")) if f.get("sha256")]
        out = {k: v for k, v in spec.items() if k not in ("kind",)}
        out.update(type="enum", default="", options=[{"value": "", "label": NONE}] + [{"value": f["sha256"], "label": f["name"]} for f in files])
    return out


# Modules that live on this computer and still keep settings in the project: the key a run teaches is one of them.
LOCAL_TITLES = {"taste": "Taste key"}
LOCAL_CATEGORY = {"taste": "system"}
LOCAL_SETTINGS = {"taste": {
    "key": {"type": "text", "default": "", "label": "Taste key",
            "hint": "Names what your ratings teach, for example a style. Everything that learns from your ratings keeps it under this name. Empty: the name is default."},
    "freeze": {"type": "bool", "default": False, "label": "Freeze learning",
               "hint": "Features keep using what they learned so far. New ratings are kept but change nothing until you switch this off."}}}


def _learns(module_id: str) -> bool:
    """Whether the module learns from the ratings of finished clips (it keeps a Taste record, or is the shot camera)."""
    if module_id == "shot_camera":
        return True
    from . import learning
    part = learning.client_part(module_id)
    return bool(part is not None and getattr(part, "KIND", None))


def _kind(module_id: str) -> str:
    """The name of what the module keeps under a Taste key, "" when it learns nothing."""
    if module_id == "shot_camera":
        return "shot_camera"
    from . import learning
    return getattr(learning.client_part(module_id), "KIND", None) or ""


#: Modules that only an NVIDIA card can run at all, however small it is.
NEEDS_CARD = {"sla", "compile_model"}


def ui_manifest(caps: dict, local=()) -> dict:
    """The module list the screens ask for. A feature that lives in the Engine and Sampler menus brings its settings and is switched
    on and off there; a station (a loader, the Enhance node) brings its own card and no menu entry."""
    out, control = [], {}
    from core import control as quarantine
    failed = quarantine.held()
    # What the compiler would leave out for a model is not offered for it in the editor either, also when editing offline.
    known = {**families({"families": catalog.family_decls()}), **families(caps)}
    for module_id, public in sorted(catalog.module_decls().items()):
        if module_id in HIDDEN_MODIFIERS:
            continue
        try:
            decl = validate({"contract": 2, **public}, source=f"backend:{module_id}")
        except SchemaError:
            decl = None
        station = decl is not None and is_station(decl)
        ui_id = UI_IDS.get(module_id, module_id)
        settings = {} if station or decl is None else {k: _spec_for_screens(v, caps) for k, v in decl.settings.items()}
        out.append({"id": ui_id, "title": public.get("title", module_id), "mount": public.get("mount", ""),
                    "settings": settings, "requires": list(public.get("requires") or ()), "uses": list(public.get("uses") or ()),
                    "uses_when": dict(public.get("uses_when") or {}), "roles": list(public.get("roles") or ()),
                    "after": [], "before": [], "stage": "", "category": public.get("category", ""), "family": public.get("family", ""), "status": public.get("status", "experimental"),
                    "learns": _learns(module_id), "kind": _kind(module_id),
                    "nodes": [NODE_NAMES.get(module_id, MODULE + module_id)] if station else []})
        if caps.get("no_card") and module_id in NEEDS_CARD:
            out[-1]["blocked"] = "Needs an NVIDIA card, and this backend has none."
        unfit = [family for family, model in known.items() if decl and decl.joins_jobs and not _usable(decl, model)]
        if unfit:
            out[-1]["unavailable_for"] = unfit
        for spec in settings.values():               # one setting of a module may need more of the model than the module does
            if spec.get("trait"):
                spec["unavailable_for"] = [family for family, model in known.items() if spec["trait"] not in model.traits]
        if decl is not None and decl.joins_jobs and decl.settings:          # a station module (SLA, Compile) is switched and found like any other: its settings live on its station
            control[ui_id] = {"controllable": True, **({"quarantine": failed[module_id]} if module_id in failed else {})}
    out += [{"id": m, "title": LOCAL_TITLES.get(m, m.capitalize()), "mount": "", "settings": dict(LOCAL_SETTINGS.get(m, {})), "requires": [], "uses": [], "uses_when": {}, "roles": [],
             "after": [], "before": [], "stage": "", "category": LOCAL_CATEGORY.get(m, ""), "family": "", "status": "proven" if m in LOCAL_SETTINGS else "experimental", "nodes": []} for m in local]
    # Keep hidden modules known to the settings editor so saving preserves their data.
    installed = [m["id"] for m in out] + sorted(HIDDEN_MODIFIERS)
    return {"contract": 1, "installed": installed, "modules": out, "failed": [], "incompatible": [],
            "control": control, "sinks": [{"node": SETTINGS, "input": "settings"}]}


def module_of(node, mods) -> Optional[str]:
    """The module a station's node name stands for, when the backend has that module."""
    if not isinstance(node, str):
        return None
    for module_id, name in NODE_NAMES.items():
        if node == name and module_id in mods:
            return module_id
    return node[len(MODULE):] if node.startswith(MODULE) and node[len(MODULE):] in mods else None
NONE = "None"
from shared import samplers as _names
SAMPLERS = {"h3": _names.H3_SAMPLERS, "ltx": _names.LTX_SAMPLERS}          # the steppers a family offers; the others get the common list
DEFAULT_SAMPLERS = _names.SAMPLERS
SCHEDULES = {"h3": _names.H3_SCHEDULERS, "ltx": _names.LTX_SCHEDULERS}
# The four groups the pipeline is shown in (tabs), as in v5. A feature sits in the group of the station it joins.
GROUPS = {"load": "Loaders", "prepare": "Preparation", "sample": "Sampling", "decode": "Render", "post": "Render", "save": "Render"}
TEXT_PRECISIONS = ("fp32", "bf16", "fp16")


def provider_choices(kind: str, caps: dict) -> List[str]:
    """What the backend offers for the attention or the compute precision, its baseline first (a single choice is no choice)."""
    offered = list((caps.get("providers") or {}).get(kind) or [])
    base = compiler.BASELINE_PROVIDERS[kind]
    return [base] + [o for o in offered if o != base] if base in offered else offered


def weight_choices(family: str, caps: dict) -> List[str]:
    """The weight formats to pick from: what the backend's card offers, limited to what this model's own loader declares."""
    offered = (caps.get("providers") or {}).get("weights") or ["stored"]
    own = declared_weights(family, caps)
    return [w for w in offered if w == "stored" or w in own]


def declared_weights(family: str, caps: dict) -> set:
    """The formats the model's own loader declares."""
    return set(((caps.get("families") or {}).get(family) or {}).get("weights") or ())

# Which files may fill a part. A model whose one part is the denoiser ships as one checkpoint file.
PART_KINDS = {"denoiser": ("denoiser",), "text_encoder": ("text_encoder",),
              "text_projection": ("text_encoder",), "video_vae": ("vae",), "audio_vae": ("vae",), "vae": ("vae",)}


def families(caps: dict) -> Dict[str, ModelDecl]:
    out = {}
    for family, public in sorted((caps.get("families") or {}).items()):
        try:
            out[family] = validate_model({"contract": 2, **public}, source=f"backend:{family}")
        except SchemaError:
            continue                                   # a family this client cannot read is left out, not fatal
    return out


def modules(caps: dict) -> Dict[str, ModuleDecl]:
    """The feature modules that join jobs, as this client's own copy of the code declares them (the backend is not asked)."""
    out = {}
    for module_id, public in sorted(catalog.module_decls().items()):
        try:
            decl = validate({"contract": 2, **public}, source=f"backend:{module_id}")
        except SchemaError:
            continue
        if decl.joins_jobs and decl.settings:
            out[module_id] = decl
    return out


def _usable(decl: ModuleDecl, model: ModelDecl) -> bool:
    return all(t in model.traits for t in decl.requires)


def _offers_negative_prompt(model: ModelDecl) -> bool:
    return "negative_prompt" in model.traits and (
        model.family != "h3" or not {"negative_erase", "shadow_negative"} <= HIDDEN_MODIFIERS
    )


def _model_files(kind: str, caps: dict, fits: str = "") -> List[dict]:
    """The backend's files of a kind, without those whose header says they are something else. `fits` ("h3:video_vae"): only that part."""
    return [f for f in caps.get("models") or [] if f.get("kind") == kind and f.get("fits") != [] and (not fits or fits in (f.get("fits") or [fits]))]


def _form_value(spec: dict):
    return NONE if spec["type"] == "model" else spec["default"]


def _files_for(part: str, caps: dict, model: Optional[ModelDecl] = None) -> List[dict]:
    kinds = ("checkpoint",) if model is not None and tuple(model.components) == ("denoiser",) else PART_KINDS.get(part, (part,))
    found = [f for f in caps.get("models") or [] if f.get("kind") in kinds
             # a whole checkpoint fills the parts its header says it carries
             or (model is not None and f.get("kind") == "checkpoint" and f"{model.family}:{part}" in (f.get("fits") or ()))]
    if model is not None:        # the backend read each file's header: a file it knows belongs to another model is not this model's
        found = [f for f in found if "fits" not in f or f"{model.family}:{part}" in f["fits"]]
    # Two parts can take the same kind of file (the video and the audio VAE): the file whose name says its part comes first.
    mine, other = part.split("_")[0], {"video": "audio", "audio": "video"}.get(part.split("_")[0])
    if part in ("video_vae", "audio_vae"):
        found.sort(key=lambda f: 0 if mine in f.get("name", "").lower() else (2 if other in f.get("name", "").lower() else 1))
    return found


def _called(files: List[dict], name: str) -> List[dict]:
    """The files a saved name can mean: the one listed under it, else those it was a name of while other files were on the backend."""
    return [f for f in files if f.get("name") == name][:1] or [f for f in files if name in (f.get("also") or ())]


def _listed_names(inputs: dict, decl, caps: dict) -> dict:
    """The files a station names, under the name each one is listed by today (it changes when a second file of that name comes or goes)."""
    for key, spec in decl.settings.items():
        if spec["type"] == "model" and inputs.get(key) not in (None, "", NONE):
            mine = _called(_model_files(spec["kind"], caps, spec.get("fits", "")), inputs[key])
            if len(mine) == 1:
                inputs[key] = mine[0]["name"]
    return inputs


def _ready(model: ModelDecl, caps: dict) -> bool:
    return all(_files_for(part, caps, model) for part in model.components if part not in model.optional)


def default_family(caps: dict) -> Optional[str]:
    """The first model the backend has every file for, the newest kind first; else the first it knows."""
    fams = families(caps)
    order = [f for f in ("h3", "sd15") if f in fams] + [f for f in fams if f not in ("h3", "sd15")]
    return next((f for f in order if _ready(fams[f], caps)), order[0] if order else None)


def sampling_for(family: str, values: dict, defaults: dict, another: bool = False) -> dict:
    """The sampling inputs a model starts with. Steps, sampler and the rest are a model's own: `another` model takes its
    defaults and keeps only the seed and the text precision. A sampler or schedule the model does not have is never kept."""
    if another:
        return {k: values[k] if k in ("seed", "text_precision") else v for k, v in defaults.items()}
    offered = {"sampler": SAMPLERS.get(family, DEFAULT_SAMPLERS), "schedule": SCHEDULES.get(family, _names.SCHEDULERS)}
    return {k: defaults[k] if k in offered and v not in offered[k] and k in defaults else v for k, v in values.items()}


def slots_for(family: str, caps: dict, keep: Optional[Dict[str, dict]] = None) -> List[dict]:
    """The stations of one model, filled with its defaults; `keep` carries values over from a previous pick."""
    model = families(caps)[family]
    d = model.baseline["defaults"]
    keep = keep or {}

    def kept(slot_id, values):
        old = keep.get(slot_id) or {}
        return {k: old.get(k, v) for k, v in values.items()}

    was = (keep.get("model") or {}).get("family")

    files = {}
    for part in model.components:
        choices = _files_for(part, caps, model)
        if part in model.optional:                      # not needed when a file already picked carries it too
            carried = any(f.get("name") in files.values() and f"{family}:{part}" in (f.get("fits") or ()) for f in caps.get("models") or [])
            files[part] = NONE if carried or not choices else choices[0]["name"]
            continue
        files[part] = choices[0]["name"] if choices else ""
    model_inputs = {"family": family, **files}
    if len(weight_choices(family, caps)) > 1:
        model_inputs["weights"] = "stored"
    for kind in ("attention", "precision"):
        if len(provider_choices(kind, caps)) > 1:
            model_inputs[kind] = provider_choices(kind, caps)[0]
    old_model = keep.get("model") or {}
    if old_model.get("family") == family:
        # A file that is gone from the backend stays named, so that is said; one that belongs to another part or model was carried over by mistake.
        there = {f.get("name") for f in caps.get("models") or []}
        for part, first in files.items():
            old = old_model.get(part, first)
            mine = _called(_files_for(part, caps, model), old) if old else []
            old = mine[0]["name"] if len(mine) == 1 else old
            if part in model.optional and old == NONE:
                model_inputs[part] = NONE
                continue
            model_inputs[part] = first if old in there and all(f["name"] != old for f in _files_for(part, caps, model)) else old
        model_inputs.update({k: old_model[k] for k in ("attention", "precision") if k in model_inputs and old_model.get(k) in provider_choices(k, caps)})
        if not caps.get("providers"):                                # the backend has not said what it offers (it is restarting): the choices wait
            model_inputs.update({k: old_model[k] for k in ("attention", "precision") if old_model.get(k)})
        if "weights" in model_inputs and old_model.get("weights") in weight_choices(family, caps):
            model_inputs["weights"] = old_model["weights"]
        elif old_model.get("weights") and not (caps.get("providers") or {}).get("weights"):
            model_inputs["weights"] = old_model["weights"]          # the backend has not said what it offers yet (it is restarting after an update): the choice waits

    prompt_inputs = {"text": ""}
    roles_prompt = [{"at": "generation.prompt", "input": "text", "label": "Prompt"}]
    if "negative_prompt" in model.traits:
        prompt_inputs["negative"] = ""  # Stored even when this model has no negative prompt control.
    if _offers_negative_prompt(model):
        roles_prompt.append({"at": "project.negative", "input": "negative", "label": "Negative prompt"})

    sampling = {"seed": 0, "steps": d.get("steps", 20), "sampler": d.get("sampler", "euler"),
                "schedule": d.get("schedule", "simple")}
    roles_sampling = [{"at": "generation.sampling", "input": "steps", "label": "Steps"},
                      {"at": "generation.sampling", "input": "sampler", "label": "Sampler"},
                      {"at": "generation.sampling", "input": "schedule", "label": "Schedule"},
                      {"at": "generation.seed", "input": "seed", "label": "Seed"}]
    if "cfg" in model.traits:
        sampling["cfg"] = d.get("cfg", 7.0)
        roles_sampling.append({"at": "generation.sampling", "input": "cfg", "label": "CFG"})
    if "flow_shift" in model.traits:
        sampling["shift"], sampling["audio_shift"] = 0.0, 0.0
        roles_sampling += [{"at": "generation.sampling", "input": "shift", "label": "Video flow shift"},
                           {"at": "generation.sampling", "input": "audio_shift", "label": "Audio flow shift"}]
    if "text_encoder" in model.components:
        sampling["text_precision"] = "fp32"

    sides = {"sides": d["size_grid"]} if d.get("size_grid") else {}           # [step, smallest, largest] side the model takes
    size_roles = [{"at": "project.video", "input": "width", "label": "Width", **sides},
                  {"at": "project.video", "input": "height", "label": "Height", **sides}]
    size = {"width": d.get("width", 512), "height": d.get("height", 512), "resolution_basis": "area"}
    size_roles.append({"at": "project.resolution_basis", "input": "resolution_basis", "label": "Resolution is the"})
    if d.get("length", 1) > 1:
        size["length"] = d["length"]
        size_roles.append({"at": "project.video", "input": "length", "label": "Length", "drives": "frames",
                           **{k: d[was] for k, was in (("grid", "length_grid"), ("fps", "fps")) if d.get(was)}})       # the frame counts and the rate the model itself makes

    extra = []
    motion_roles = [{"at": f"assets.{name}", "input": name} for name in ("motion_context", "motion_sound")] if family == "h3" else []
    extra.append({"id": "settings", "group": "Sampling", "node": SETTINGS, "station": True, "hidden": True,
                  "inputs": kept("settings", {"settings": "{}", **{r["input"]: "" for r in motion_roles}}), "roles": motion_roles})
    for module_id, decl in modules(caps).items():
        if not _usable(decl, model) or not is_station(decl):
            continue
        slot_id = f"module.{module_id}"
        extra.append({"id": slot_id, "group": GROUPS.get(decl.station, "Sampling"), "node": NODE_NAMES.get(module_id, MODULE + module_id), "station": True, "module": module_id,
                      "inputs": _listed_names(kept(slot_id, {k: _form_value(spec) for k, spec in decl.settings.items()}), decl, caps), "roles": []})

    # The aspect ratio source only shapes Width and Height, on this computer: every model can have it.
    extra.insert(0, {"id": "source_image", "group": "Preparation", "node": START, "station": True,
                     "inputs": kept("source_image", {"media_id": "", "fit": "crop", "align": "center"}), "roles": [{"at": "assets.source_image", "input": "media_id", "label": "Aspect ratio source"}]})

    if "start_picture" in model.traits:
        for place, (sid, node, role, label) in enumerate((("first_frame", FIRST, "assets.first_frame", "First frame"), ("last_frame", LAST, "assets.last_frame", "Last frame")), 1):
            if sid == "last_frame" and not {"video_stream", "guide_frames"} & set(model.traits):
                continue                                       # a picture has no end: its model reads the first one, as the picture to edit
            extra.insert(place, {"id": sid, "group": "Preparation", "node": node, "station": True,
                             "inputs": kept(sid, {"media_id": ""}), "roles": [{"at": role, "input": "media_id", "label": label}]})

    if "guide_frames" in model.traits:
        extra.extend([
            {"id": f"guide_{n}", "group": "Preparation", "node": GUIDE, "station": True, "inputs": kept(f"guide_{n}", {"media_id": "", "at": 0.0, "strength": 1.0}),
             "roles": [{"at": f"assets.guide_{n}", "input": "media_id", "label": f"Guide frame {n}"}]} for n in range(1, GUIDES + 1)])

    if "references" in model.traits:
        extra.extend([
            {"id": f"reference_{n}", "group": "Preparation", "node": REFERENCE, "station": True, "inputs": kept(f"reference_{n}", {"media_id": ""}),
             "roles": [{"at": f"assets.reference_{n}", "input": "media_id", "label": f"Reference {n}"}]} for n in range(1, 10)])

    return [
        {"id": "model", "group": "Loaders", "node": MODEL, "station": True, "inputs": model_inputs,
         "roles": [{"at": "generation.model", "input": "family", "label": "Model"}]},
        {"id": "prompt", "group": "Preparation", "node": PROMPT, "station": True,
         "inputs": kept("prompt", prompt_inputs), "roles": roles_prompt},
        {"id": "size", "group": "Preparation", "node": SIZE, "station": True, "inputs": kept("size", size),
         "roles": size_roles},
        {"id": "sampling", "group": "Sampling", "node": SAMPLING, "station": True,
         "inputs": sampling_for(family, kept("sampling", sampling), sampling, another=bool(was) and was != family),
         "roles": roles_sampling},
    ] + extra


def _own_to_a_model(slot_id: str) -> bool:
    """The stations whose values belong to one model: its files, its sampling and its feature cards."""
    return slot_id in ("model", "sampling") or slot_id.startswith("module.")


def switch_family(slots: List[dict], was: Optional[str], picked: str, caps: dict) -> List[dict]:
    """`picked`'s stations, filled from the screen's `slots`. Each model keeps its own values: those of the model being left are
    remembered on the model station, and come back when it is picked again. The seed and the text precision stay as they are."""
    keep = {s["id"]: s.get("inputs") or {} for s in slots}
    held = next((s.get("by_family") for s in slots if s.get("id") == "model"), None)
    held = {k: v for k, v in held.items() if isinstance(v, dict)} if isinstance(held, dict) else {}
    if was != picked and "model" in keep:
        keep["model"] = dict(keep["model"], family=was)          # the files on the page are still the other model's
        if was:
            held[was] = {i: dict(v) for i, v in keep.items() if _own_to_a_model(i)}
        back = {i: dict(v) for i, v in (held.get(picked) or {}).items() if _own_to_a_model(i) and isinstance(v, dict)}
        if "sampling" in back:
            back["sampling"].update({k: v for k, v in (keep.get("sampling") or {}).items() if k in ("seed", "text_precision")})
        keep.update(back)
    fresh = slots_for(picked, caps, keep)
    return [dict(s, by_family=held) if held and s["id"] == "model" else s for s in fresh]


def describe(node: str, caps: dict, family: Optional[str] = None) -> Optional[dict]:
    """A station's form, in the shape the app draws any node's form in."""
    fams = families(caps)
    model = fams.get(family) if family else None

    def combo(name, choices, required=True, **extra):
        return {"name": name, "type": "COMBO", "choices": list(choices), "required": required, **extra}

    def number(name, kind, default, lo, hi, step=None, **extra):
        out = {"name": name, "type": kind, "default": default, "min": lo, "max": hi, "required": True, **extra}
        if step is not None:
            out["step"] = step
        return out

    if node == MODEL:
        widgets = [combo("family", list(fams), tooltip="Which model makes the video or picture.")]
        parts = model.components if model else sorted({p for m in fams.values() for p in m.components})
        for part in parts:
            names_of = [f["name"] for f in _files_for(part, caps, model)]
            if model is not None and part in model.optional:
                widgets.append(combo(part, [NONE] + names_of, required=False,
                                     tooltip=f"A {part.replace('_', ' ')} file. None: the one inside the text encoder or denoiser file is used."))
                continue
            widgets.append(combo(part, names_of, tooltip=f"The {part.replace('_', ' ')} file, from the backend's model folders."))
        if model is not None and len(weight_choices(family, caps)) > 1:
            widgets.append(combo("weights", weight_choices(family, caps), required=False,
                                 tooltip="How the model's big layers are stored while it runs. stored keeps the file exactly. int8 and fp8 use about half the memory. The mx and fp4 choices are faster still on a Blackwell card and a little less exact."))
        widgets.append(combo("attention", provider_choices("attention", caps) or ["sdpa"], required=False, default="sdpa",
                             labels={"sdpa": "PyTorch SDPA (automatic)", "sage": "SageAttention", "flash": "FlashAttention", "comfy_kitchen": "Comfy Kitchen INT8"},
                             tooltip="How the denoiser computes dense attention. Unsupported calls use PyTorch SDPA."))
        if model is not None and len(provider_choices("precision", caps)) > 1:
            widgets.append(combo("precision", provider_choices("precision", caps), required=False,
                                 tooltip="The numbers the model computes in. bf16 is the usual choice; fp16 can be a little more exact on cards without bf16; fp32 is slow and large."))
        title = "Model"
    elif node == PROMPT:
        widgets = [{"name": "text", "type": "STRING", "multiline": True, "default": "", "required": True}]
        if model is None or _offers_negative_prompt(model):
            widgets.append({"name": "negative", "type": "STRING", "multiline": True, "default": "", "required": False})
        title = "Prompt"
    elif node == SIZE:
        widgets = [number("width", "INT", 512, 64, 4096, 32), number("height", "INT", 512, 64, 4096, 32),
                   combo("resolution_basis", ("short", "long", "area"), required=False,
                         tooltip="What Width and Height mean when the scene's picture sets the shape: its shorter side, its longer side, or the pixel count.")]
        if model is None or model.baseline["defaults"].get("length", 1) > 1:
            widgets.append(number("length", "INT", 124, 5, 3600, 1, tooltip="Frames. A model that only makes certain lengths rounds up to its next one."))
        title = "Size"
    elif node == SAMPLING:
        schedules = SCHEDULES.get(family or "", _names.SCHEDULERS)
        widgets = [number("seed", "INT", 0, 0, 2 ** 53 - 1, tooltip="The number the starting noise is made from. The same seed with the same settings gives the same clip."),
                   number("steps", "INT", 20, 1, 200, tooltip="How many passes the model makes over the clip. More is slower and usually cleaner."),
                   combo("sampler", SAMPLERS.get(family or "", DEFAULT_SAMPLERS), tooltip="How each step turns noise into picture. The one picked at first is the one the model was made for."),
                   combo("schedule", schedules, tooltip="How the steps are shared between the rough shapes and the fine detail. The one picked at first suits the model.")]
        if model is None or "cfg" in model.traits:
            widgets.append(number("cfg", "FLOAT", 7.0, 0.0, 30.0, 0.1, label="CFG", tooltip="How closely the prompt is followed. Low is looser, too high burns the colours."))
        if model is None or "flow_shift" in model.traits:
            tip = "0 uses the model's own (12 for video, 3 for audio). Higher spends more steps on the noisy end."
            widgets.append(number("shift", "FLOAT", 0.0, 0.0, 100.0, 0.5, label="Video flow shift", tooltip=tip))
            widgets.append(number("audio_shift", "FLOAT", 0.0, 0.0, 100.0, 0.5, label="Audio flow shift", tooltip=tip))
        if model is None or "text_encoder" in model.components:
            widgets.append(combo("text_precision", TEXT_PRECISIONS, required=False,
                                 tooltip="The numbers the text encoder computes in while it reads the prompt. fp32 is the most exact; bf16 and fp16 use less memory."))
        title = "Steps and sampler"
    elif node == START:
        widgets = [{"name": "media_id", "type": "STRING", "multiline": False, "default": "", "required": False,
                    "tooltip": "Sets the shape (width and height) of the video from this picture. It is not the first frame: use First frame for that."}]
        if model is None or "start_picture" in model.traits:
            widgets.append(combo("fit", ["crop", "pad", "stretch"], required=False, default="crop", label="First and last frame fit",
                                 labels={"crop": "Fill (crop)", "pad": "Fit (black bars)", "stretch": "Stretch"},
                                 tooltip="What happens to a first or last frame whose shape is not the clip's. Fill cuts the edges off, "
                                         "Fit keeps the whole picture between black bars, Stretch distorts it to the shape."))
            from .videoprep import ALIGNS
            widgets.append(combo("align", list(ALIGNS), required=False, default="center", label="Crop keeps",
                                 labels={k: k.capitalize() for k in ALIGNS},
                                 tooltip="Which part of a first or last frame stays when Fill cuts its edges off."))
        title = "Aspect ratio source"
    elif node in (FIRST, LAST):
        first = node == FIRST
        widgets = [{"name": "media_id", "type": "STRING", "multiline": False, "default": "", "required": False,
                    "tooltip": "The picture the clip starts with: the model begins from it (image to video). Empty: made from the prompt alone." if first else
                               "The picture the clip ends on. Empty: the end is free."}]
        title = "First frame" if first else "Last frame"
    elif node == GUIDE:
        widgets = [{"name": "media_id", "type": "STRING", "multiline": False, "default": "", "required": False,
                    "tooltip": "A picture the clip passes through at its time. Empty: not used."},
                   number("at", "FLOAT", 0.0, 0.0, 600.0, 0.1, label="Time", tooltip="When the clip shows this picture, in seconds from its start."),
                   number("strength", "FLOAT", 1.0, 0.05, 1.0, 0.05, label="Strength", tooltip="How closely the clip keeps to this picture at that moment. 1 shows it as it is.")]
        title = "Guide frame"
    elif node == REFERENCE:
        widgets = [{"name": "media_id", "type": "STRING", "multiline": False, "default": "", "required": False,
                    "tooltip": "A picture the shot refers to as <Picture 1>, <Picture 2> ... in the prompt, counted without the empty slots. "
                               "A First frame and a Last frame come after them in that count (before them for a model that makes pictures). Empty: not used."}]
        title = "Reference"
    elif node == SETTINGS:
        widgets = [{"name": "settings", "type": "STRING", "multiline": True, "default": "{}", "required": False,
                    "tooltip": "The settings of the features in Models & Pipeline and the Sampler. Change them there."}]
        title = "Settings"
    elif module_of(node, modules(caps)):
        decl = modules(caps)[module_of(node, modules(caps))]
        widgets = [_widget(key, spec, caps) for key, spec in decl.settings.items()]
        title = decl.title
    else:
        return None
    return {"node": node, "title": title, "description": "", "category": "FunUI", "widgets": widgets,
            "sockets": [], "outputs": [], "output_names": []}


def _widget(key: str, spec: dict, caps: dict) -> dict:
    """One declared setting as a form field."""
    base = {"name": key, "label": spec.get("label", key), "tooltip": spec.get("hint", ""), "required": False}
    kind = spec["type"]
    if kind == "model":
        out = {**base, "type": "COMBO", "choices": [NONE] + [f["name"] for f in _model_files(spec["kind"], caps, spec.get("fits", ""))],
               "default": NONE, "file": True}
    elif kind in ("int", "float"):
        out = {**base, "type": kind.upper(), "default": spec["default"]}
        out.update({k: spec[k] for k in ("min", "max", "step") if k in spec})
    elif kind == "bool":
        out = {**base, "type": "BOOLEAN", "default": spec["default"]}
    elif kind == "enum":
        out = {**base, "type": "COMBO", "choices": [o["value"] for o in spec["options"]], "default": spec["default"],
               "labels": {str(o["value"]): o.get("label") or str(o["value"]) for o in spec["options"]}}
    else:
        out = {**base, "type": "STRING", "multiline": kind == "multiline", "default": spec["default"]}
    if spec.get("group"):
        out["group"] = spec["group"]
    if spec.get("only_with"):
        out["needs_module"] = [spec["only_with"]]
    if spec.get("when"):
        out["shows"] = [{"input": k, "when": v if isinstance(v, list) else [v]} for k, v in spec["when"].items()]
    return out


def _file_value(value, spec, caps, where, decl, problems):
    """A model-file setting's value as the file's sha256 ('' for none). A file name is read as the file it names."""
    if value in (None, "", NONE):
        return ""
    files = _model_files(spec["kind"], caps, spec.get("fits", ""))
    def named(those):
        return [f for f in those if f.get("sha256") == value][:1] or _called(those, value)
    hits = named(files)
    if len({f.get("sha256") for f in hits}) > 1:
        problems.append(f"{decl.title}: the backend has {len(hits)} different files called {value} now. Pick the one you mean for {spec['label']}.")
        return ""
    hit = hits[0] if hits else None
    other = None if hit else next(iter(named(_model_files(spec["kind"], caps))), None)
    if other is not None:
        problems.append(f"{decl.title}: {other['name']} is made for another part or model. Pick another file for {spec['label']}, or none.")
        return ""
    if hit is None or not hit.get("sha256"):
        problems.append(f"{where}: {decl.title}: {value} is not among the backend's files" + ("" if hit is None else " yet (it is still being read)") + ".")
        return ""
    return hit["sha256"]


def _shown(spec: dict, decl, raw: dict) -> bool:
    """Whether a setting applies given the module's other values (its `when`): a file picked for something that is switched off must not
    block the run, even when the file is gone."""
    for key, want in (spec.get("when") or {}).items():
        own = decl.settings.get(key)
        if key in raw:
            have = raw[key]
        elif own is not None:
            have = own.get("default")
        else:
            continue                                  # not a setting of this module: not judged here
        if have not in (want if isinstance(want, list) else [want]):
            return False
    return True


def _zeroed(spec: dict, decl, raw: dict) -> bool:
    """Whether the strengths a file is applied at (`unused_at_zero`) are all 0: the file is then never read."""
    keys = spec.get("unused_at_zero") or []
    values = [raw.get(k, (decl.settings.get(k) or {}).get("default")) for k in keys]
    return bool(keys) and all(not isinstance(v, bool) and v == 0 for v in values)


def _runs(decl, raw: dict, off: set) -> bool:
    """Whether a module is on: not turned off in the project, and its own switch (if it has one) is on."""
    if decl.id in off:
        return False
    return not decl.switch or bool(raw.get(decl.switch, decl.settings[decl.switch].get("default")))


def _file_setting(value, spec, caps, where, decl, raw: dict, off: set, problems) -> str:
    """One module's file setting. A file nothing is going to read (module off, strengths 0) cannot stop the run."""
    if not _shown(spec, decl, raw):
        return ""
    found = []
    sha = _file_value(value, spec, caps, where, decl, found)
    if _runs(decl, raw, off) and not _zeroed(spec, decl, raw):
        problems.extend(found)
    return sha


def tree_of(slots: List[dict]) -> dict:
    """The settings tree the menus keep, {module id: {setting: value}, "_off": {...}}; {} when there is none or it is not readable."""
    import json
    for slot in slots:
        if isinstance(slot, dict) and slot.get("node") == SETTINGS:
            raw = (slot.get("inputs") or {}).get("settings")
            try:
                tree = json.loads(raw) if isinstance(raw, str) else raw
            except ValueError:
                return {}
            return tree if isinstance(tree, dict) else {}
    return {}


def switched_off(tree: dict, caps: dict) -> set:
    """The features this project turned off (one by one, all, the guidance ones, the camera one)."""
    off = tree.get("_off") if isinstance(tree.get("_off"), dict) else {}
    ids = {i for i in (off.get("modules") or []) if isinstance(i, str)}
    if UI_IDS["shot_camera"] in ids:
        ids.add("shot_camera")
    decls = modules(caps)
    if off.get("all") is True:
        ids |= set(decls)
    elif off.get("guidance") is True:
        ids |= {i for i, d in decls.items() if d.category == "guidance"}
    if off.get("camera") is True:
        ids.add("shot_camera")
    from core import control
    ids |= {i for i in control.held() if i in decls}                # a module that failed a run stays out until it is released
    keep = off.get("keep") if isinstance(off.get("keep"), list) else []
    return ids - {i for i in keep if isinstance(i, str)}            # what this one run is about (a training preview's LoRA) is on, whatever is off


def _current(value, spec):
    """A saved choice that was removed since, as the one that took its place."""
    return (spec.get("renamed_options") or {}).get(value, value) if isinstance(value, str) else value


def module_settings(slots: List[dict], caps: dict) -> Tuple[Dict[str, dict], List[str]]:
    """What the stations and the menus hold, as the compiler's settings: file names become the files' sha256."""
    out, problems = {}, []
    decls = {m: d for m, d in modules(caps).items() if m not in HIDDEN_MODIFIERS}
    tree = tree_of(slots)
    off = switched_off(tree, caps)
    for slot in slots:
        module_id = slot.get("module") if isinstance(slot, dict) else None
        decl = decls.get(module_id)
        if decl is None:
            continue
        values = {}
        for key, value in (slot.get("inputs") or {}).items():
            spec = decl.settings.get(key)
            if spec is None:
                continue
            if spec["type"] == "model":
                values[key] = _file_setting(value, spec, caps, slot["id"], decl, slot.get("inputs") or {}, off, problems)
            else:
                values[key] = _current(value, spec)
        out[module_id] = values
    # The prompt menu saves its public id. Older projects can carry the
    # engine id as well, so the current editor value must win in either order.
    camera = tree.get(UI_IDS["shot_camera"])
    if isinstance(camera, dict):
        tree = {**tree, "shot_camera": camera}
    for module_id, own in tree.items():
        decl = decls.get(module_id)
        if decl is None or is_station(decl) or not isinstance(own, dict):
            continue
        values = {}
        for key, value in own.items():
            spec = decl.settings.get(key)
            if spec is None:
                continue
            if spec["type"] == "model":
                values[key] = _file_setting(value, spec, caps, "settings", decl, own, off, problems)
            else:
                values[key] = _current(value, spec)
        out[module_id] = values
    return out, problems


def _only_with(settings: Dict[str, dict], decls: Dict[str, ModuleDecl], off: set, traits=None) -> None:
    """A setting that counts only while another module runs (`only_with`) goes back to its default when that module does not. `traits`: what the
    picked model offers; a module that needs more than that does not run on it, whatever its switch says."""
    def runs(module_id):
        decl = decls.get(module_id)
        if decl is None or module_id in off or (traits is not None and not set(decl.requires) <= set(traits)):
            return False
        return not decl.switch or bool((settings.get(module_id) or {}).get(decl.switch, decl.settings[decl.switch].get("default")))
    for module_id, values in settings.items():
        for key, spec in (decls[module_id].settings if module_id in decls else {}).items():
            if key in values and spec.get("only_with") and not runs(spec["only_with"]):
                values[key] = spec.get("default")


def _by_id(slots: List[dict]) -> Dict[str, dict]:
    return {s.get("id"): (s.get("inputs") or {}) for s in slots if isinstance(s, dict)}


def apply_inputs(slots: List[dict], edits: Dict[str, Dict[str, Any]]) -> Tuple[List[dict], List[str]]:
    """Values from the main window's controls, addressed {slot id: {input: value}}."""
    refused = []
    out = [dict(s, inputs=dict(s.get("inputs") or {})) for s in slots]
    index = {s["id"]: s for s in out}
    for slot_id, values in (edits or {}).items():
        slot = index.get(slot_id)
        if slot is None or not isinstance(values, dict):
            refused.append(f"There is no station {slot_id!r} to set.")
            continue
        slot["inputs"].update(values)
    return out, refused


PAGE_ADDS = {"prepare", "full", "carried"}          # what the page puts on a picked file's station for one run (app/ui/features/generate/inputs.js)


def needs_rebuild(fresh: List[dict], slots: List[dict]) -> bool:
    """Whether the slots a screen sent are another model's (different stations, or different inputs on the model's own stations).
    A feature's card may carry extra inputs the screens add (the enhancer's picture); that is no reason to start the pipeline over."""
    if [s.get("node") for s in fresh] != [s.get("node") for s in slots]:
        return True
    return any(set(a.get("inputs", {})) != set(b.get("inputs", {})) - PAGE_ADDS for a, b in zip(fresh, slots) if not str(a.get("id", "")).startswith("module."))


def shape_to(width, height, ratio: float, basis: str, step: int = 32):
    """Width and height after a picture of `ratio` (width / height) sets the shape: Width and Height give the shorter side (short), the longer
    side (long) or the pixel count (area); results are multiples of `step`. 1024 x 1024 with 16:9: short 1824 x 1024, long 1024 x 576, area 1376 x 768."""
    width, height = int(width or 0), int(height or 0)
    if width <= 0 or height <= 0 or ratio <= 0:
        return width, height
    if basis == "short":
        short = min(width, height)
        w, h = (short * ratio, short) if ratio >= 1 else (short, short / ratio)
    elif basis == "long":
        long = max(width, height)
        w, h = (long, long / ratio) if ratio >= 1 else (long * ratio, long)
    else:
        h = (width * height / ratio) ** 0.5
        w = h * ratio
    snap = lambda v: max(step, int(round(v / step)) * step)
    return snap(w), snap(h)


def _shaped(size: dict, slots: List[dict]) -> dict:
    """The size the run uses: Width and Height, reshaped by the picture the scene's aspect ratio source holds (when it is a known picture)."""
    width, height = size.get("width"), size.get("height")
    mid = next(((sl.get("inputs") or {}).get("media_id") for sl in slots if isinstance(sl, dict) and any(r.get("at") == "assets.source_image" for r in sl.get("roles") or [])), None)
    if mid:
        try:
            from core import media
            info = media.get(str(mid)) or {}
            w, h = int(info.get("width") or 0), int(info.get("height") or 0)
        except Exception:  # noqa: BLE001  an unknown picture leaves the size as it is
            w = h = 0
        if w > 0 and h > 0:
            width, height = shape_to(width, height, w / h, size.get("resolution_basis") or "area")
    return {"width": width, "height": height}


def project_of(slots: List[dict], caps: dict) -> dict:
    """What the stations hold, as the compiler's project snapshot."""
    by = _by_id(slots)
    m, p, s, g = by.get("model", {}), by.get("prompt", {}), by.get("size", {}), by.get("sampling", {})
    family = m.get("family")
    model = families(caps).get(family) if isinstance(family, str) else None
    files, unread, several, lost = {}, [], {}, {}
    if model is not None:
        for part in model.components:
            name = m.get(part) or ""
            if part in model.optional and name == NONE:
                name = ""
            hits = _called(_files_for(part, caps, model), name) if name else []
            hit = hits[0] if hits else None
            if name and not hits and caps.get("models"):
                word = part.replace("_", " ").replace("vae", "VAE")
                lost[part] = f"{word[:1].upper()}{word[1:]}: {name} is not on the backend any more. Put the file back, or pick another one in Settings > Models & Pipeline."
            if len(hits) > 1:
                if all(f.get("sha256") for f in hits):
                    word = part.replace("_", " ").replace("vae", "VAE")
                    several[part] = f"{word[:1].upper()}{word[1:]}: the backend has {len(hits)} different files called {name} now. Pick the one you mean in Settings > Models & Pipeline."
                else:
                    unread.append(name)
            elif hit and hit.get("sha256"):
                files[part] = {"name": name, "sha256": hit["sha256"]}
            elif hit:
                unread.append(name)
    sampling = {k: g[k] for k in ("steps", "sampler", "schedule", "cfg", "shift", "audio_shift") if k in g}
    providers = {k: m[k] for k in ("attention", "precision") if m.get(k) in provider_choices(k, caps)}
    return {
        **({"unread": unread} if unread else {}),
        **({"several": {**several, **lost}} if several or lost else {}),
        **({"providers": providers} if providers else {}),
        "model": {"family": family, "mode": "baseline", "files": files,
                  **({"text_precision": g["text_precision"]} if g.get("text_precision") else {}),
                  **({"weights": m["weights"]} if m.get("weights") in weight_choices(family or "", caps)
                                              or (not (caps.get("providers") or {}).get("weights") and m.get("weights") in declared_weights(family or "", caps)) else {})},      # while the backend restarts, a choice it declares is kept
        "prompt": p.get("text") or "",
        "negative": (p.get("negative") or "") if model and _offers_negative_prompt(model) else "",
        "size": {**_shaped(s, slots), "length": s.get("length", 1)},
        "seed": g.get("seed", 0), "sampling": sampling,
        "media": _media_of(slots),
    }


MEDIA_FILES: Dict[str, str] = {}          # sha256 -> path of a picture this computer sends along (the run uploads what the backend lacks)
_SHA_CACHE: Dict[tuple, str] = {}


def _prepared(path, name: str, settings, problems: Optional[list]):
    """A reference video as the project's Video input card says, when the page sent its settings along (`settings`: their JSON)."""
    import json
    if not settings or path.suffix.lower() not in (".mp4", ".webm", ".mov", ".mkv", ".avi"):
        return path
    from core.video_pipe import ClipError
    from . import videoprep
    try:
        options = json.loads(settings) if isinstance(settings, str) else settings
        return videoprep.ready(path, options if isinstance(options, dict) else {})
    except (ClipError, OSError, ValueError, KeyError) as exc:
        if problems is not None:
            problems.append(f"The reference video {name} cannot be prepared: {str(exc).rstrip('.')}. Change it in Project > Video input.")
        return path


def _media_of(slots: List[dict], gone: Optional[list] = None, problems: Optional[list] = None) -> Dict[str, list]:
    """{role: [{"sha256", "name"}]} (and "carried" on the last frame of the scene before) for the pictures the stations hold; the role is the one the backend's model reads. Roles whose file is
    no longer on this computer are added to `gone`, videos that cannot be prepared are told in `problems`."""
    import hashlib
    from core import media
    from . import videoprep
    out: Dict[str, list] = {}
    by = _by_id(slots)
    canvas = _shaped(by.get("size") or {}, slots)                    # the first, last and guide frames are brought to this shape here
    fit = (by.get("source_image") or {}).get("fit") or "crop"
    align = (by.get("source_image") or {}).get("align") or "center"
    for slot in slots:
        for role in slot.get("roles") or []:
            at = role.get("at") or ""
            mid = (slot.get("inputs") or {}).get(role.get("input")) if at.startswith("assets.") else None
            if not mid or at == "assets.source_image":
                continue                                   # the scene's aspect ratio source only gives the shape, the app reads it; the model is not given it
            at = {"assets.first_frame": "assets.source_image", "assets.last_frame": "assets.last_image"}.get(at, at)       # the model's own names for its first and last picture
            path = media.path_for(str(mid))
            if path is None or not path.is_file():
                if gone is not None:
                    gone.append(at[len("assets."):])
                continue
            name = path.name
            if (slot.get("inputs") or {}).get("prepare"):
                path = _prepared(path, str((media.get(str(mid)) or {}).get("name") or name), slot["inputs"]["prepare"], problems)
                name = Path(name).stem + path.suffix
            guide = at.startswith("assets.guide_")
            if (guide or at in ("assets.source_image", "assets.last_image")) and all(isinstance(v, int) and v > 0 for v in canvas.values()):
                try:
                    path = videoprep.fitted(path, canvas["width"], canvas["height"], fit, align)
                    name = Path(name).stem + path.suffix
                except (OSError, ValueError):
                    pass                                     # not a picture this computer can read: sent as it is, the backend says so
            key = (str(path), path.stat().st_mtime_ns, path.stat().st_size)
            sha = _SHA_CACHE.get(key)
            if sha is None:
                h = hashlib.sha256()
                with open(path, "rb") as fh:
                    for chunk in iter(lambda: fh.read(1 << 20), b""):
                        h.update(chunk)
                sha = _SHA_CACHE[key] = h.hexdigest()
            MEDIA_FILES[sha] = str(path)
            out.setdefault(at[len("assets."):], []).append({"sha256": sha, "name": name, **({"carried": True} if (slot.get("inputs") or {}).get("carried") is True else {}),
                                                         **({k: slot["inputs"][k] for k in ("at", "strength") if k in slot["inputs"]} if guide else {})})
    return out


def taste_of(slots: List[dict]) -> Optional[dict]:
    """The Taste key the run teaches, as {"key", "freeze"}. Freeze counts without a key too: it then stops the default one.
    None when neither is set."""
    t = _by_id(slots).get("taste") or {}
    kept = tree_of(slots).get("taste") or {}                  # the Taste key setting of Models & Pipeline is kept in the settings tree
    key = str(t.get("key") or kept.get("key") or "").strip()
    # The tree is what the menus edit, so it wins; the station's own copy only counts when the tree says nothing. Reading "either one is on"
    # left a key frozen for good: switching freeze off in the menu could never undo an older "on" kept in the station.
    freeze = kept["freeze"] if "freeze" in kept else t.get("freeze")
    return {"key": key, "freeze": bool(freeze)} if key or freeze else None


def _one_taste_key(slots: List[dict]) -> List[dict]:
    """An older project kept the Taste key on a station of its own as well: it moves to the settings, its one place now."""
    import json
    if not any(isinstance(s, dict) and s.get("node") == TASTE for s in slots):
        return slots
    chosen, tree = taste_of(slots), tree_of(slots)
    rest = [s for s in slots if not (isinstance(s, dict) and s.get("node") == TASTE)]
    if chosen is None:
        return rest
    if not any(isinstance(s, dict) and s.get("node") == SETTINGS for s in rest):
        rest.append({"id": "settings", "group": "Sampling", "node": SETTINGS, "station": True, "hidden": True, "inputs": {"settings": "{}"}, "roles": []})
    kept = json.dumps({**tree, "taste": {**(tree.get("taste") or {}), **chosen}})
    return [dict(s, inputs={**(s.get("inputs") or {}), "settings": kept}) if isinstance(s, dict) and s.get("node") == SETTINGS else s for s in rest]


def _ideas_apart(slots: List[dict]) -> List[dict]:
    """A project saved while Ideas was a part of Attention steering: it gets the switch Ideas has now, set the way that project worked."""
    import json
    tree = tree_of(slots)
    old = tree.get("attention_steering")
    if not isinstance(old, dict) or "ideas" in tree:
        return slots
    alone = old.get("ideas_only") is True
    steering = {k: v for k, v in old.items() if k not in ("ideas_only", "full_dictionary")}
    if alone:
        steering["enabled"] = False
    tree = {**tree, "attention_steering": steering,
            "ideas": {"enabled": old.get("enabled") is True and (alone or old.get("force") is not True), "full_dictionary": old.get("full_dictionary") is True}}
    off = tree.get("_off")
    if isinstance(off, dict) and isinstance(off.get("modules"), list) and "attention_steering" in off["modules"]:
        tree["_off"] = {**off, "modules": [*off["modules"], "ideas"]}
    return [dict(s, inputs={**(s.get("inputs") or {}), "settings": json.dumps(tree)}) if isinstance(s, dict) and s.get("node") == SETTINGS else s for s in slots]


def _ideas_use(slots: List[dict]) -> List[dict]:
    """A project saved with the switch "Only ideas tensor": that is one of the ways of "How ideas are used" now."""
    import json
    tree = tree_of(slots)
    ideas = tree.get("ideas")
    if not isinstance(ideas, dict) or "only_tensor" not in ideas:
        return slots
    kept = {k: v for k, v in ideas.items() if k != "only_tensor"}
    if ideas["only_tensor"] is True:
        kept.setdefault("use", "only")
    tree = {**tree, "ideas": kept}
    return [dict(s, inputs={**(s.get("inputs") or {}), "settings": json.dumps(tree)}) if isinstance(s, dict) and s.get("node") == SETTINGS else s for s in slots]


def _all_loras(slot: dict) -> dict:
    """A project saved while the LoRA page still had "How many": a file past that number was not used, so it is taken out and stays unused."""
    inputs = slot.get("inputs")
    if not isinstance(inputs, dict) or "count" not in inputs:
        return slot
    try:
        used = int(inputs["count"])
    except (TypeError, ValueError):
        used = 1
    kept = {k: v for k, v in inputs.items() if k != "count" and not (k.startswith("file_") and k[5:].isdigit() and int(k[5:]) > used)}
    return dict(slot, inputs=kept)


def regroup(slots: List[dict], caps: dict) -> List[dict]:
    """The model's own stations in the app's four groups, whatever group an older saved layout gave them."""
    mods = modules(caps)
    slots = _ideas_use(_ideas_apart(_one_taste_key(slots)))
    out = []
    for slot in slots:
        node = slot.get("node") if isinstance(slot, dict) else None
        stale = module_of(node, mods)
        if stale and not is_station(mods[stale]):
            continue                                   # an older layout kept a card for a feature that now lives in the menus
        group = None
        if node == MODEL:
            group = "Loaders"
        elif node in (PROMPT, SIZE, START, FIRST, LAST, GUIDE):
            group = "Preparation"
        elif node in (SAMPLING, SETTINGS):
            group = "Sampling"
        elif module_of(node, mods):
            if module_of(node, mods) == "lora":
                slot = _all_loras(slot)
            group = GROUPS.get(mods[module_of(node, mods)].station, "Sampling")
        out.append(dict(slot, group=group) if group else slot)
    if not any(isinstance(s, dict) and s.get("node") == SETTINGS for s in out):
        out.append({"id": "settings", "group": "Sampling", "node": SETTINGS, "station": True, "hidden": True, "inputs": {"settings": "{}"}, "roles": []})
    return out


def _missing_on_backend(inactive, caps: dict) -> List[str]:
    """A feature switched on here that the connected backend cannot run stops the run and is named, never left out silently."""
    out = []
    unavailable = caps.get("modules_unavailable") or {}
    for module_id, why in inactive:
        if why != "not installed on the server":
            continue
        title = (catalog.module_decls().get(module_id) or {}).get("title", module_id)
        if caps.get("no_card") and module_id in NEEDS_CARD:
            out.append(f"{title} needs an NVIDIA card, and this backend has none. Switch it off in Settings > Models & Pipeline.")
        elif module_id in unavailable:
            out.append(f"{title} is not available on the backend ({unavailable[module_id]}). If it comes with an add-on, open it in Settings > Models & Pipeline and press Install: FunUI asks before restarting when the install is finished.")
        else:
            out.append(f"{title} is missing on the backend, which runs older code than this app: update the backend (Settings > Updates).")
    return out


def _unknown_there(active: Dict[str, dict], caps: dict) -> List[str]:
    """Settings of the modules in this run that the connected backend, running older code, does not have. It would leave them out or use
    something else in their place, so the run is refused and the setting named. One that is missing there but still at its default says nothing."""
    out, there = [], caps.get("module_decls") or {}
    for module_id, values in active.items():
        theirs = (there.get(module_id) or {}).get("settings")
        own = catalog.module_decls().get(module_id)
        if not isinstance(theirs, dict) or own is None:
            continue
        for key, spec in own["settings"].items():
            value = values.get(key, spec.get("default"))
            if not all(values.get(k) in (v if isinstance(v, list) else [v]) for k, v in (spec.get("when") or {}).items()):
                continue                                   # it is not shown, so it does nothing
            name = f"{own.get('title', module_id)}: {spec.get('label', key)}"
            if key not in theirs:
                if value != spec.get("default"):
                    out.append(f"{name} is a setting the backend does not have yet, because it runs older code than this app. Update the backend (Settings > Updates), or put the setting back to its default.")
            elif spec.get("type") == "enum" and not spec.get("keep_missing"):
                known = [o.get("value") for o in theirs[key].get("options") or []]
                if known and value not in known:
                    label = next((o.get("label", value) for o in spec.get("options") or [] if o.get("value") == value), value)
                    out.append(f"{name} has no \"{label}\" on the backend, which runs older code than this app. Update the backend (Settings > Updates), or pick another one.")
    return out


def plan(slots: List[dict], caps: dict, scene_prompt: bool = False) -> dict:
    """The answer the app expects from a pipeline check: queueable, the frozen request, and why not.
    `scene_prompt`: a check of the stations alone. The prompt is the scene's and goes in when a run is made, so an empty one is not
    reported as missing here (the frozen request then carries a stand-in word, never sent: the run builds its own)."""
    project = project_of(slots, caps)
    if scene_prompt and not str(project.get("prompt") or "").strip():
        project["prompt"] = "scene"
    project["settings"], missing = module_settings(slots, caps)
    waiting = [f"{n} is still being read by the backend (a big file takes a while the first time). Try again in a moment." for n in project.pop("unread", [])]
    several = project.pop("several", {})
    gone, unfit = [], []
    project["media"] = _media_of(slots, gone, unfit)
    names = {"source_image": "First frame", "last_image": "Last frame", **{f"guide_{n}": "Guide frame" for n in range(1, GUIDES + 1)}}
    gone = [f"The {names.get(role, role.replace('_', ' '))} this run uses is no longer on this computer. Pick it again, or remove it." for role in dict.fromkeys(gone)]
    fams = families(caps)
    off = switched_off(tree_of(slots), caps) | HIDDEN_MODIFIERS
    model = fams.get(project["model"].get("family"))
    _only_with(project["settings"], modules(caps), off, model.traits if model is not None else None)
    p = compiler.compile_plan(project, [d for i, d in modules(caps).items() if i not in off], fams, caps)
    if several:                                            # picked, but not one file: said in its own words instead
        words = [part.replace("_", " ").replace("vae", "VAE") for part in several]
        p.refusals[:] = [r for r in p.refusals if not any(r.endswith(f" {w} file, and none is picked.") for w in words)]
        p.refusals.extend(several.values())
    if waiting:
        p.refusals[:] = [r for r in p.refusals if not r.endswith("file, and none is picked.")]          # the file is picked, only not read yet
    p.refusals[:] = [r for r in p.refusals if ": no file is picked for " not in r or not any(r.split(": no file is picked for ")[0] in m for m in missing)]      # a file is picked, and what is wrong with it is said below
    p.refusals.extend(waiting)
    p.refusals.extend(missing)
    p.notes.extend(_held_back(project["settings"], caps))
    p.refusals.extend(gone)
    p.refusals.extend(unfit)
    p.refusals.extend(_missing_on_backend(p.inactive, caps))
    p.refusals.extend(_unknown_there(p.settings, caps))
    manifest = p.manifest if p.ok and not (missing or gone or unfit) else None
    if manifest is not None:
        # The baseline-only sampling keys a model takes; others stay out of the frozen request.
        allowed = {"steps", "sampler", "schedule"} | ({"cfg"} if "cfg" in fams[project["model"]["family"]].traits else set()) \
            | ({"shift", "audio_shift"} if "flow_shift" in fams[project["model"]["family"]].traits else set())
        manifest["sampling"] = {k: v for k, v in manifest["sampling"].items() if k in allowed}
        if {"clarity", "output_save"} & set(manifest["settings"]) and _carries(tree_of(slots), caps):
            manifest["keep_clean"] = True               # the next scene continues from the frames as generated, not from the look or the watermark
    chosen = taste_of(slots)
    if manifest is not None and chosen is not None:
        from . import taste
        if chosen["key"] and not taste.valid(chosen["key"]):
            p.refusals.append(f"Taste key: {chosen['key']!r} can't be a key name. {taste.KEY_RULE}")
            manifest = None
        else:
            manifest["taste"] = chosen                      # read and removed on this computer when the run is sent
    by_module = {s.get("module"): s["id"] for s in slots if isinstance(s, dict) and s.get("module")}
    skipped = [{"slot": by_module[m], "why": why} for m, why in p.inactive if m in by_module and why != "no file picked"]
    return {"slots": slots, "refused": [], "incomplete": list(p.refusals), "skipped": skipped, "notes": list(p.notes),
            "queueable": manifest is not None, "prompt": manifest}


def _held_back(settings: dict, caps: dict) -> List[str]:
    """Modules that are switched on here but sit out because they broke a run."""
    from core import control
    out = []
    for module_id in control.held():
        decl = modules(caps).get(module_id)
        if decl is None or module_id in HIDDEN_MODIFIERS or not decl.switch:
            continue
        if (settings.get(module_id) or {}).get(decl.switch, decl.settings[decl.switch].get("default")):
            out.append(f"{decl.title} is switched on but sits out since it broke a run. Turn it back on in Settings > Models & Pipeline.")
    return out


def _carries(tree: dict, caps: dict) -> bool:
    """Whether Continuity hands the end of a finished scene to the one after it."""
    decl = catalog.module_decls().get("continuity")
    if decl is None or (tree.get("_off") or {}).get("all") is True or "continuity" in switched_off(tree, caps):
        return False
    own = tree.get("continuity") if isinstance(tree.get("continuity"), dict) else {}
    return any(own.get(key, decl["settings"][key]["default"]) is True for key in ("motion", "carry", "tail_video", "tail_audio"))


def _switchable(decl) -> bool:
    """Whether a station module has a switch of its own (SLA, Compile): only those can be left out of a run."""
    return bool(decl.switch)


def hold_failed(error) -> bool:
    """A run failed inside a feature module: that module stays off for later runs until the person turns it back on. Out-of-memory and
    stops are not the module's fault. -> whether a module was newly switched off."""
    from core import control
    module = (error or {}).get("module") if isinstance(error, dict) else ""
    reason = str((error or {}).get("reason") or "") if isinstance(error, dict) else ""
    if not module or "out of memory" in reason.lower() or "interrupt" in reason.lower() or "is not on this server" in reason:
        return False
    decl = modules({}).get(module)
    if (error or {}).get("refused"):                                    # it said what to change: switching it off would hide the fix the person makes next
        return False
    if decl is None or (is_station(decl) and not _switchable(decl)):          # a loader or a station with no switch of its own is the model's structure: a run without it is no run
        return False
    return control.hold(module, reason or "it raised an error")
