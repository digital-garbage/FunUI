"""How a video was made, kept inside the video file itself: the model files, the features that took part, the sampling, the size, the seed and the prompt.

It is read from the frozen request of the run, so it says what really ran, not what the screens showed. An MP4 carries it in a `uuid` box after
everything else, a PNG in a text chunk before its end: players skip both, and not one byte of the picture or the sound is touched.
What a file says may come from anywhere, so reading it checks every value against what the features declare."""

from __future__ import annotations

import json
import os
import re
import struct
import zlib
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from shared.settings import check_values

from . import stations

VERSION = 1
BOX = bytes.fromhex("46756e5549526563697065000a1d5e21")          # "FunUIRecipe" and five bytes of our own
PNG = b"\x89PNG\r\n\x1a\n"
KEYWORD = b"FunUI recipe"
MOST = 1 << 20                      # bytes: nothing FunUI writes comes near it
BOXES = 10_000                      # a file with more top-level boxes than this was not made by a camera or an encoder
LEFT_OUT = {"continuity", "output_save"}          # they join scenes and save files: not how this video was made
KEPT_WORDS = {("prompt_enhancer", "engine_model"), ("streaming", "timed"), ("block_repeat", "blocks"), ("sla", "dense_steps")}       # other text settings are long instructions, chats and paths
SAMPLING = ("steps", "sampler", "schedule", "cfg", "shift", "audio_shift")
_SHA = re.compile(r"\A[0-9a-f]{64}\Z")


# --- what it says ---------------------------------------------------------------------------------

def of(manifest: dict, caps: dict, made: Optional[dict] = None) -> dict:
    """The recipe of the run this frozen request asks for. `made`: how the page asked for it (the prompt as it was typed)."""
    model, inputs = manifest.get("model") or {}, manifest.get("inputs") or {}
    names = {f.get("sha256"): f.get("name") for f in caps.get("models") or [] if f.get("sha256")}
    decls, settings = stations.modules(caps), {}
    for module_id, values in (manifest.get("settings") or {}).items():
        decl = decls.get(module_id)
        if decl is None or module_id in LEFT_OUT or module_id in stations.HIDDEN_MODIFIERS:
            continue
        own = {}
        for key, value in values.items():
            kind = (decl.settings.get(key) or {}).get("type")
            if kind == "model":
                if value:
                    own[key] = {"name": names.get(value) or "", "sha256": value}
            elif kind in ("text", "multiline") and (module_id, key) not in KEPT_WORDS or kind is None:
                continue
            else:
                own[key] = value
        settings[module_id] = own
    out = {"v": VERSION, "app": "FunUI", "family": model.get("family"), "files": {k: dict(v) for k, v in (model.get("files") or {}).items()},
           "weights": model.get("weights") or "stored", "text_precision": model.get("text_precision") or "",
           "providers": dict(manifest.get("providers") or {}), "seed": manifest.get("seed"), "sampling": dict(manifest.get("sampling") or {}),
           "size": dict(manifest.get("size") or {}), "prompt": inputs.get("prompt") or "", "negative": inputs.get("negative") or "", "modules": settings}
    pictures = {role: len(items) for role, items in (inputs.get("media") or {}).items() if items}
    if pictures:
        out["pictures"] = pictures                     # how many were given, not which: they stay on the computer they are on
    typed = (made or {}).get("typed")
    if isinstance(typed, dict):
        out["typed"] = {k: typed[k] for k in ("text", "anchor", "postfix", "timed") if isinstance(typed.get(k), str)}
    return out


def _step_of(tool: str, model: str, options: dict) -> dict:
    return {"tool": str(tool), "model": str(model or ""), "options": {str(k): v for k, v in (options or {}).items() if isinstance(v, (str, int, float, bool))}}


# --- in the file ----------------------------------------------------------------------------------

def _boxes(fh, end: int):
    """(kind, where its content starts, where it ends) of each top-level MP4 box."""
    at = 0
    for _ in range(BOXES):
        if at + 8 > end:
            return
        fh.seek(at)
        size, kind = struct.unpack(">I4s", fh.read(8))
        head = 8
        if size == 1:
            size, head = struct.unpack(">Q", fh.read(8).ljust(8, b"\0"))[0], 16
        elif size == 0:
            size = end - at
        if size < head or at + size > end:
            return
        yield kind, at + head, at + size
        at += size


def _place(path) -> Tuple[Optional[bytes], int]:
    """(the recipe's raw text, where its box starts): the text is None when the file holds none. A box is only looked for in an MP4."""
    end = os.path.getsize(path)
    with open(path, "rb") as fh:
        for kind, start, stop in _boxes(fh, end):
            if kind == b"uuid" and stop - start >= 16:
                fh.seek(start)
                if fh.read(16) == BOX:
                    return (fh.read(stop - start - 16) if stop - start - 16 <= MOST else None), start - 8
    return None, end


def _chunks(fh, end: int):
    at = len(PNG)
    while at + 12 <= end:
        fh.seek(at)
        size, kind = struct.unpack(">I4s", fh.read(8))
        if at + 12 + size > end:
            return
        yield kind, at, size
        at += 12 + size


def _is_png(path) -> bool:
    with open(path, "rb") as fh:
        return fh.read(len(PNG)) == PNG


def _is_mp4(path) -> bool:
    with open(path, "rb") as fh:
        return fh.read(8)[4:] == b"ftyp"


def _raw(path) -> Optional[bytes]:
    if _is_mp4(path):
        return _place(path)[0]
    if _is_png(path):
        with open(path, "rb") as fh:
            for kind, at, size in _chunks(fh, os.path.getsize(path)):
                if kind == b"iTXt" and size <= MOST:
                    fh.seek(at + 8)
                    data = fh.read(size)
                    if data.startswith(KEYWORD + b"\0\0\0\0\0"):
                        return data[len(KEYWORD) + 5:]
    return None


def read(path) -> Optional[dict]:
    """The recipe this file carries, or None: a file FunUI did not generate, or one that was made without it."""
    try:
        raw = _raw(path)
        got = json.loads(raw.decode("utf-8")) if raw else None
    except (OSError, ValueError, RecursionError, struct.error):
        return None
    return got if isinstance(got, dict) and isinstance(got.get("family"), str) else None


def write(path, recipe: dict) -> bool:
    """Put the recipe into the file, unless it carries one. -> whether it carries this one now. The file is only added to."""
    data = json.dumps(recipe, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if len(data) > MOST:
        return False
    if _is_mp4(path):
        if _place(path)[1] != os.path.getsize(path):
            return False
        with open(path, "rb") as fh:                     # a last box that says "up to the end of the file" would swallow ours, and so would a file that is cut short
            stop = max((end for _kind, _start, end in _boxes(fh, os.path.getsize(path))), default=0)
        if stop != os.path.getsize(path) or _open_ended(path):
            return False
        with open(path, "ab") as fh:
            fh.write(struct.pack(">I4s", 8 + 16 + len(data), b"uuid") + BOX + data)
        return True
    if _is_png(path):
        if _raw(path) is not None:
            return False
        with open(path, "rb") as fh:
            at = next((at for kind, at, _size in _chunks(fh, os.path.getsize(path)) if kind == b"IEND"), None)
            if at is None:
                return False
            fh.seek(at)
            tail = fh.read()
        body = KEYWORD + b"\0\0\0\0\0" + data
        with open(path, "r+b") as fh:
            fh.seek(at)
            fh.write(struct.pack(">I", len(body)) + b"iTXt" + body + struct.pack(">I", zlib.crc32(b"iTXt" + body)) + tail)
        return True
    return False


def _open_ended(path) -> bool:
    with open(path, "rb") as fh:
        last = None
        for _kind, start, _stop in _boxes(fh, os.path.getsize(path)):
            last = start
        if last is None:
            return True
        fh.seek(last - 8)
        return struct.unpack(">I", fh.read(4))[0] == 0


def carry(src, dest, tool: str = "", model: str = "", options: Optional[dict] = None) -> None:
    """`dest` was made from `src` by Upscale or Interpolate: it carries the same recipe, and that step. Nothing to carry: nothing happens."""
    got = read(src)
    if got is None:
        return
    steps = got.get("steps") if isinstance(got.get("steps"), list) else []
    try:
        write(dest, {**got, "steps": [*steps[:20], _step_of(tool, model, options or {})]})
    except OSError:
        pass                                             # the video itself is there: a full disk must not lose it


# --- back into the stations -----------------------------------------------------------------------

def _text(value, most: int = 100_000) -> str:
    return value[:most] if isinstance(value, str) else ""


def _number(value, low, high):
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) and low <= value <= high else None


def _found(file, among: List[dict]) -> Tuple[str, bool]:
    """(the name to put on the station, whether the backend has it) for a file a recipe names: by its content first, a renamed file is the same file."""
    file = file if isinstance(file, dict) else {}
    name, sha = _text(file.get("name"), 1000), file.get("sha256")
    hit = next((f for f in among if _SHA.match(str(sha or "")) and f.get("sha256") == sha), None) or next(iter(stations._called(among, name) if name else []), None)
    return (hit["name"], True) if hit else (name, False)


def onto(slots: List[dict], recipe: dict, caps: dict) -> Tuple[List[dict], dict]:
    """The stations set the way the recipe says. -> (slots, {"missing": [file names the backend does not have], "project": what the project itself keeps}).
    Features the video was made without are switched off. Raises ValueError for a model this app or backend does not know."""
    fams = stations.families(caps)
    family = recipe.get("family")
    if family not in fams:
        raise ValueError(f"This video was made with a model that is not offered here ({_text(family, 60)}).")
    model, missing = fams[family], []
    slots = [dict(s, inputs=dict(s.get("inputs") or {})) for s in slots]
    by = {s.get("id"): s for s in slots}
    was = ((by.get("model") or {}).get("inputs") or {}).get("family")
    if was != family:
        if "model" in by:
            by["model"]["inputs"]["family"] = family
        slots = [dict(s, inputs=dict(s.get("inputs") or {})) for s in stations.switch_family(slots, was, family, caps)]
        by = {s["id"]: s for s in slots}
    listed = bool(caps.get("models"))                    # with no backend its files are not known: the names go in, and nothing is called missing

    def file_for(file, among):
        name, there = _found(file, among)
        if name and not there and listed:
            missing.append(name)
        return name

    m = by["model"]["inputs"]
    files = recipe.get("files") if isinstance(recipe.get("files"), dict) else {}
    for part in model.components:
        if part in files:
            m[part] = file_for(files[part], stations._files_for(part, caps, model)) or m.get(part) or ""
        elif part in model.optional:
            m[part] = stations.NONE
    if "weights" in m and recipe.get("weights") in ("stored", *stations.weight_choices(family, caps), *stations.declared_weights(family, caps)):
        m["weights"] = recipe["weights"]
    for kind, value in (recipe.get("providers") if isinstance(recipe.get("providers"), dict) else {}).items():
        if kind in m and value in stations.provider_choices(kind, caps):
            m[kind] = value

    s, sampling = by["sampling"]["inputs"], recipe.get("sampling") if isinstance(recipe.get("sampling"), dict) else {}
    s.update({k: v for k, v in sampling.items() if k in SAMPLING and k in s and (isinstance(v, str) and len(v) < 100 if k in ("sampler", "schedule") else _number(v, 0, 10_000) is not None)})
    if "text_precision" in s and recipe.get("text_precision") in ("fp32", "bf16", "fp16"):
        s["text_precision"] = recipe["text_precision"]
    seed = recipe.get("seed")
    seed = seed if isinstance(seed, int) and not isinstance(seed, bool) and 0 <= seed < 2 ** 63 else None
    if seed is not None:
        s["seed"] = seed

    _features(slots, by, recipe.get("modules") if isinstance(recipe.get("modules"), dict) else {}, caps, model, file_for)

    size = recipe.get("size") if isinstance(recipe.get("size"), dict) else {}
    whole = {k: int(size[k]) for k, most in (("width", 16384), ("height", 16384), ("length", 100_000), ("fps", 240)) if _number(size.get(k), 1, most) is not None}
    by["size"]["inputs"].update({k: v for k, v in whole.items() if k in by["size"]["inputs"]})
    typed = recipe.get("typed") if isinstance(recipe.get("typed"), dict) else {}
    project = {**whole, "seed": seed, "prompt": _text(recipe.get("prompt")), "negative": _text(recipe.get("negative")),
               "takes_negative": stations._offers_negative_prompt(model),
               "typed": {k: _text(typed[k]) for k in ("text", "anchor", "postfix") if isinstance(typed.get(k), str)},
               "pictures": {str(k)[:40]: n for k, n in (recipe.get("pictures") if isinstance(recipe.get("pictures"), dict) else {}).items() if isinstance(n, int) and 0 < n < 100}}
    typed_lines = typed.get("timed")
    if isinstance(typed_lines, str):                     # Streaming's own lines as they were typed: the request holds them with the prefix already in front
        _tree_set(by, "streaming", {"timed": _text(typed_lines)})
    return slots, {"missing": list(dict.fromkeys(missing)), "project": project}


def _tree_set(by: Dict[str, dict], module_id: str, values: dict) -> None:
    tree = stations.tree_of(list(by.values()))
    if module_id in tree and isinstance(tree[module_id], dict):
        tree[module_id].update(values)
        by["settings"]["inputs"]["settings"] = json.dumps(tree)


def _features(slots, by, ran: dict, caps: dict, model, file_for) -> None:
    tree = stations.tree_of(slots)
    was_off = tree.get("_off") if isinstance(tree.get("_off"), dict) else {}
    on = set()
    for module_id, decl in stations.modules(caps).items():
        if module_id in LEFT_OUT or module_id in stations.HIDDEN_MODIFIERS or not stations._usable(decl, model):
            continue
        station = stations.is_station(decl)
        slot = next((s for s in slots if s.get("module") == module_id), None)
        if station and slot is None:
            continue                                     # this model has no use for it
        ui_id = stations.UI_IDS.get(module_id, module_id)
        held = slot["inputs"] if station else dict(tree.get(ui_id) or tree.get(module_id) or {})
        own = ran.get(module_id)
        if not isinstance(own, dict):                    # the video was made without it
            if decl.switch:
                held[decl.switch] = False
            elif station:
                held.update({k: stations.NONE for k, spec in decl.settings.items() if spec["type"] == "model"})
        else:
            on |= {module_id, ui_id}
            plain = {k: v for k, v in own.items() if k in decl.settings and decl.settings[k]["type"] != "model" and isinstance(v, (str, int, float, bool)) and len(str(v)) < 100_000}
            good = {}
            for key, value in plain.items():             # one at a time: a value this version does not take leaves only that setting as it is
                clean, problems, notes = check_values(module_id, {key: {k: v for k, v in decl.settings[key].items() if k != "when"}}, {key: value})
                if not problems and not notes:
                    good[key] = clean[key]
            held.update(good)
            for key, spec in decl.settings.items():
                if spec["type"] != "model":
                    continue
                among = stations._model_files(spec["kind"], caps, spec.get("fits", ""))
                name = file_for(own[key], among) if own.get(key) else ""
                held[key] = (name or stations.NONE) if station else (next((f.get("sha256") for f in among if f["name"] == name and f.get("sha256")), name) if name else "")
        if station:
            slot.pop("bypassed", None) if isinstance(own, dict) else None
        elif held:
            tree[ui_id] = held
            if ui_id != module_id:
                tree.pop(module_id, None)
    # What was switched off stays noted for the features this video did not use. The switches that turn off many at once would turn off these too.
    off = {k: v for k, v in was_off.items() if k not in ("all", "guidance", "camera", "keep", "modules")}
    left = [i for i in (was_off.get("modules") or []) if isinstance(i, str) and i not in on]
    tree["_off"] = {**off, **({"modules": left} if left else {})}
    by["settings"]["inputs"]["settings"] = json.dumps(tree)
