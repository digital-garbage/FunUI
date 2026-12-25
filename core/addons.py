"""Optional features that need packages the pack does not force on anyone.

A person switches one on in Settings ▸ Models & Pipeline; nothing is installed then. The wish is written to
addons.json, and the next backend start installs what is missing (before any module imports it),
through the same never-moves-anything-installed path an update uses (update.install_lines).

State of an add-on: available (not wanted, not installed), pending (wanted, not installed yet),
installed (wanted and installed), disabled (installed, but switched off). Code that depends on one
asks `enabled(id)`. An add-on this machine cannot run (no NVIDIA GPU) is not offered at all.
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import os
import platform
import sys
import threading

from . import config, log

_lock = threading.Lock()

_SPACY_MODEL = ("en_core_web_sm @ https://github.com/explosion/spacy-models/releases/download/"
                "en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl")

# preshed 3.0.14 breaks spaCy's model loading (OverflowError: Python int too large to convert to C
# ssize_t, in Tokenizer.from_disk) on Python 3.13; 3.0.13 loads fine.
PRESHED_PIN = "preshed<3.0.14"


def _nvidia_gpu() -> bool:
    """nvidia-vfx ships wheels for x86-64 Linux and Windows only, and needs a CUDA card."""
    if sys.platform not in ("linux", "win32") or platform.machine().lower() not in ("x86_64", "amd64"):
        return False
    try:
        import torch
        return bool(torch.cuda.is_available() and torch.version.cuda and torch.cuda.get_device_capability() >= (7, 5))   # RTX starts at Turing
    except Exception:  # noqa: BLE001
        return False


ADDONS = (
    {"id": "nvidia_rtx", "title": "NVIDIA RTX",
     "hint": "AI upscaling and frame interpolation for finished images and videos. Installs NVIDIA's nvidia-vfx package under its licence.",
     "requires": ("nvidia-vfx>=0.2",), "modules": ("nvvfx",), "floors": {"nvidia-vfx": "0.2"}, "offered": _nvidia_gpu},
    {"id": "camera", "title": "Automatic camera and focus",
     "hint": "Lets Movement infusion aim camera moves, cuts, transitions and focus at the right things in your prompts, using spaCy.",
     "requires": ("spacy>=3.8,<3.9", PRESHED_PIN, _SPACY_MODEL), "modules": ("spacy", "en_core_web_sm"), "offered": lambda: True},
    {"id": "lora_training", "title": "LoRA training",
     "hint": "Train your own LoRA from your media and rated results. Installs onnxruntime for automatic tagging.",
     "requires": ("onnxruntime>=1.17",), "modules": ("onnxruntime",), "offered": lambda: True},
)
_BY_ID = {a["id"]: a for a in ADDONS}
_LEGACY_IDS = {"nvidia_vsr": "nvidia_rtx", "nvidia_framegen": "nvidia_rtx"}


def _version_tuple(v) -> tuple:
    out = []
    for part in str(v).split("."):
        digits = "".join(ch for ch in part if ch.isdigit())
        if not digits:
            break
        out.append(int(digits))
    return tuple(out)


def _old(addon) -> bool:
    """True when a package the add-on needs is installed below the version it needs ("floors"): present, but not usable."""
    from . import update
    for name, floor in (addon.get("floors") or {}).items():
        have = update._installed_version(name)
        if have is not None and _version_tuple(have) < _version_tuple(floor):
            return True
    from .update import above_cap, parse_requirement
    for line in addon.get("requires") or ():
        parsed = parse_requirement(line)
        if parsed and above_cap(*parsed):           # a release its own "<" limit rules out, such as preshed 3.0.14 for spaCy
            return True
    return False


def _cut_off(addon) -> bool:
    """True when a package's files are here but not its record, which pip writes last: its install was cut off, so it is installed again.
    Another build of the package counts (onnxruntime-gpu for onnxruntime)."""
    from importlib import metadata
    from . import update
    plain = lambda n: str(n or "").lower().replace("_", "-")
    names = [plain((update.parse_requirement(line) or (line.split("@")[0].strip(),))[0]) for line in addon.get("requires") or ()]
    missing = [name for name in names if update._installed_version(name) is None]
    if not missing:
        return False
    here = {plain(d.name) for d in metadata.distributions()}
    return any(not any(n == name or n.startswith(name + "-") for n in here) for name in missing)


def _present(addon) -> bool:
    return all(importlib.util.find_spec(m) is not None for m in addon["modules"]) and not _old(addon) and not _cut_off(addon)


def _read() -> dict | None:
    try:
        data = json.loads(config.ADDONS_FILE.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("it is not a list of add-ons")
        if not isinstance(data.get("wanted", []), list) or not all(isinstance(i, str) for i in data.get("wanted", [])) \
                or not isinstance(data.get("failed", {}), dict):
            raise ValueError("an entry is in the wrong shape")
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:          # not silently: the choices in it would be gone, so it is set aside and said
        bad = config.ADDONS_FILE.with_name(config.ADDONS_FILE.name + ".bad")
        n = 1
        while bad.exists():
            n += 1
            bad = config.ADDONS_FILE.with_name(f"{config.ADDONS_FILE.name}.bad{n}")
        try:
            os.replace(config.ADDONS_FILE, bad)
            kept = f"it was kept as {bad.name}"
        except OSError:
            kept = "it could not be set aside"
        log.alert("add-ons", f"the list of switched-on add-ons could not be read ({exc}); {kept}, and every installed add-on counts as on.")
        return None
    return data


def _write(data: dict) -> bool:
    tmp = config.ADDONS_FILE.with_suffix(".tmp")
    try:
        tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
        os.replace(tmp, config.ADDONS_FILE)
        return True
    except OSError as exc:
        log.warning("add-ons", f"could not write {config.ADDONS_FILE.name}: {exc}. The choice was not saved.")
        return False


def _wanted(data) -> set:
    """What was asked for. With no file yet, whatever is already installed counts as wanted: the packs
    people installed before add-ons existed must not go quiet."""
    if data is not None and isinstance(data.get("wanted"), list):
        return {_LEGACY_IDS.get(i, i) for i in data["wanted"] if i in _BY_ID or i in _LEGACY_IDS}
    return {a["id"] for a in ADDONS if _present(a)}


def enabled(addon_id: str) -> bool:
    """Wanted and installed: the only state in which code may use the add-on."""
    addon_id = _LEGACY_IDS.get(addon_id, addon_id)
    a = _BY_ID.get(addon_id)
    return bool(a) and a["offered"]() and addon_id in _wanted(_read()) and _present(a)


def packages(addon_id: str) -> tuple:
    """What pip installs for the add-on."""
    return _BY_ID[addon_id]["requires"]


def listing() -> list[dict]:
    """[{id, title, hint, state, failed}] for every add-on this machine can run."""
    data = _read()
    wanted, failed = _wanted(data), (data or {}).get("failed") or {}
    out = []
    for a in ADDONS:
        if not a["offered"]():
            continue
        here, want = _present(a), a["id"] in wanted
        out.append({"id": a["id"], "title": a["title"], "hint": a["hint"],
                    "state": ("installed" if here else "available" if failed.get(a["id"]) else "pending") if want else ("disabled" if here else "available"),   # a failed install is offered again, not "pending"
                    "failed": failed.get(a["id"]) if not here else None})
    return out


def set_wanted(addon_id: str, on: bool) -> bool:
    """Record the wish. False when there is no such add-on here. Turning one on clears its failure, which is how a retry is asked for."""
    a = _BY_ID.get(addon_id)
    if a is None or not a["offered"]():
        return False
    with _lock:
        data = _read() or {}
        wanted = _wanted(_read())
        wanted = wanted | {addon_id} if on else wanted - {addon_id}
        failed = dict(data.get("failed") or {})
        if on:
            failed.pop(addon_id, None)
        return _write({"wanted": sorted(wanted), "failed": failed})


def preshed_broken() -> bool:
    """True when the installed preshed is the release that cannot load spaCy models."""
    try:
        from importlib import metadata
        v = tuple(int(x) for x in metadata.version("preshed").split(".")[:3])
    except Exception:  # noqa: BLE001
        return False
    return v >= (3, 0, 14)
