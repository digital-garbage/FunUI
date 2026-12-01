"""A project saved by v5 holds its pipeline as ComfyUI nodes. This reads the values out of those nodes by what they do
(their roles and the loader inputs v5 named) and lays them into the model's own stations.

Nothing here talks to a backend: the stations come from the capabilities handed in, as in `stations`.
"""

import json
from typing import Any, Dict, List, Tuple

from . import catalog, stations
from core import legacy

_LOADER_FILE = ("model_name", "unet_name", "ckpt_name")


def is_v5(slots: List[dict]) -> bool:
    """Slots made of ComfyUI nodes: none of them is the v6 model station."""
    return bool(slots) and not any(isinstance(s, dict) and s.get("node") == stations.MODEL for s in slots)


def _input(slot: Dict[str, Any], *names: str):
    for name in names:
        value = (slot.get("inputs") or {}).get(name)
        if value is not None and not (isinstance(value, list) and len(value) == 2):       # a link is no value
            return value
    return None


def _settings_tree(slots: List[dict]) -> dict:
    """The module values v5 kept in its settings node (one JSON text), under today's names; {} when none."""
    for slot in slots:
        raw = _input(slot, "settings") if slot.get("node") == "FunUIModifierSettings" else None
        if isinstance(raw, str):
            try:
                tree = legacy.data(json.loads(raw))
            except ValueError:
                continue
            if isinstance(tree, dict):
                return tree
    return {}


_NODE_TO_MODULE = {"FunUIEnhancePrompt": "prompt_enhancer"}


def _module_of(node, known: dict) -> str:
    """The module a v5 node belonged to: FunUIShotCamera -> shot_camera."""
    if not isinstance(node, str) or not node.startswith("FunUI"):
        return ""
    if node in _NODE_TO_MODULE:
        return _NODE_TO_MODULE[node]
    import re
    guess = re.sub(r"(?<!^)(?=[A-Z])", "_", node[5:]).lower()
    return guess if guess in known else ""


def _file(caps: dict, kinds, name) -> str:
    """The name when the backend has such a file (as the kind), else ''."""
    if not isinstance(name, str) or not name or name == "None":
        return ""
    return name if any(f.get("name") == name and f.get("kind") in kinds for f in caps.get("models") or []) else ""


def from_v5(slots: List[dict], caps: dict) -> Tuple[List[dict], List[str]]:
    """(the model's stations with v5's values in them, what could not come across)."""
    notes: List[str] = []
    by_id = {s.get("id"): s for s in slots if isinstance(s, dict)}
    by_role: Dict[str, List[dict]] = {}
    for s in slots:
        for r in s.get("roles") or []:
            by_role.setdefault(r.get("at"), []).append(s)
    fams = stations.families(caps)
    family = "h3" if "h3" in fams and any(str(s.get("node", "")).startswith("MiniMaxH3") for s in slots) else stations.default_family(caps)
    if family is None:
        return slots, ["There is no model to bring this pipeline to."]
    keep: Dict[str, dict] = {}

    def put(slot_id, **values):
        keep.setdefault(slot_id, {}).update({k: v for k, v in values.items() if v is not None and v != ""})

    loader = by_id.get("model") or {}
    denoiser = _file(caps, ("denoiser", "checkpoint"), _input(loader, *_LOADER_FILE))
    put("model", denoiser=denoiser,
        text_encoder=_file(caps, ("text_encoder",), _input(by_id.get("clip") or {}, "clip_name")),
        video_vae=_file(caps, ("vae", "video_vae"), _input(by_id.get("vae") or {}, "vae_name")),
        audio_vae=_file(caps, ("vae", "audio_vae"), _input(by_id.get("audio_vae") or {}, "vae_name")),
        weights="mxfp8" if _input(loader, "mxfp8") else None,
        attention=_input(loader, "attention") if _input(loader, "attention") not in (None, "default") else None)
    if not denoiser and _input(loader, *_LOADER_FILE):
        notes.append(f"The model file {_input(loader, *_LOADER_FILE)!r} is not on this backend: pick one.")
    enhance = (by_role.get("generation.prompt") or [{}])[0]
    negative = (by_role.get("project.negative") or [{}])[0]
    put("prompt", text=_input(enhance, "text"), negative=_input(negative, "text"))
    aspect = (by_role.get("project.resolution_basis") or [by_id.get("aspect") or {}])[0]
    r2v = by_id.get("r2v") or {}
    put("size", width=_input(aspect, "width", "target_width"), height=_input(aspect, "height", "target_height"),
        resolution_basis=_input(aspect, "basis"), length=_input(r2v, "length"))
    sampler = (by_role.get("generation.sampling") or [{}])[0]
    seeds = (by_role.get("generation.seed") or [sampler])[0]
    name, schedule = _input(sampler, "sampler_name"), _input(sampler, "scheduler")
    if name is not None and name not in stations.SAMPLERS.get(family, stations.DEFAULT_SAMPLERS):
        notes.append(f"The sampler {name!r} is not offered here (some of v5's samplers are features now: look in the Sampler menu).")
        name = None
    if schedule is not None and schedule not in stations._names.SCHEDULERS:
        notes.append(f"The scheduler {schedule!r} is not offered here.")
        schedule = None
    put("sampling", steps=_input(sampler, "steps"), sampler=name, schedule=schedule, cfg=_input(sampler, "cfg"), seed=_input(seeds, "seed"))
    put("source_image", media_id=_input(by_id.get("source_image") or {}, "media_id"))
    for n in range(1, 16):
        put(f"reference_{n}", media_id=_input(by_id.get(f"ref_source_{n}") or {}, "media_id"))
    out = stations.slots_for(family, caps, keep)

    tree = _settings_tree(slots)
    known = catalog.module_decls()
    ours = {}
    for module_id, values in tree.items():
        if module_id == "_off":
            ours["_off"] = values
        elif module_id in known and isinstance(values, dict):
            ours[module_id] = {k: v for k, v in values.items() if k in (known[module_id].get("settings") or {})}
        elif module_id in stations.UI_IDS.values() and isinstance(values, dict):
            back = next(m for m, u in stations.UI_IDS.items() if u == module_id)
            card = next((s for s in out if s.get("module") == back), None)
            if card is not None:
                card["inputs"].update({k: v for k, v in values.items() if k in card["inputs"]})
        else:
            notes.append(f"The settings of {module_id!r} are not part of this version and were left out.")
    for slot in slots:                                   # v5 kept a module's own switch on its node, not in the settings text
        module_id = _module_of(slot.get("node"), known)
        switch = _input(slot, "enabled")
        if module_id and isinstance(switch, bool) and isinstance(ours.get(module_id, {}), dict):
            ours.setdefault(module_id, {})["enabled"] = switch
    holder = next((s for s in out if s.get("node") == stations.SETTINGS), None)
    if holder is not None:
        holder["inputs"]["settings"] = json.dumps(ours)
    return out, notes
