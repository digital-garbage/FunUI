"""Results the person rated, found in their saved projects.

A render's rating lives on its scene (and on each earlier take); this reads the project files and
lists every rated result that still has a file, newest project first. The wording of a rating is
the rating feature's (`app/ui/features/rating/choices.js`): a number from 6 up is liked, a lower
one disliked, and "Disliked: bad image" / "Disliked: bad composition" say which way it went.
"""

from __future__ import annotations

import json
import re

from .store import kind_of

WORKED_ON = ("funui_upscaled", "funui_interpolated")            # where Upscale and Interpolate put what they made of a clip
FORGET = "-Just forget it-"
LABEL_TITLES = {"liked": "Liked results", "disliked": "Disliked results", "bad_composition": "Bad composition results",
                "bad_image": "Bad image results"}


def label_of(rating) -> str | None:
    v = str(rating or "").replace("|loved", "").strip()
    if not v or v == FORGET:
        return None
    if v == "Disliked: bad image":
        return "bad_image"
    if v == "Disliked: bad composition":
        return "bad_composition"
    if v.isdigit():
        return "liked" if int(v) >= 6 else "disliked"
    return "disliked" if v.startswith("Disliked") else None


def _media(raw):
    if not isinstance(raw, dict):
        return None
    name = raw.get("filename")
    if not isinstance(name, str) or not kind_of(name):
        return None
    return {"filename": name, "subfolder": str(raw.get("subfolder") or ""), "type": raw.get("type") if raw.get("type") in ("output", "temp", "input") else "output"}


INCLUDE = ("prefix", "main", "postfix", "variables")


def prompt_caption(text, doc=None, include=("main",), expand=None, resolve=None) -> str:
    """A rated result's prompt as a caption, from the parts asked for.

    `include` names the parts: prefix and postfix are the project's anchor and postfix, main is the scene's own words,
    variables fills in `$name` (left as written when not asked for). `expand(text)` is the app's shortcut
    expansion; `resolve(text, variables)` fills the variables in.
    """
    doc = doc if isinstance(doc, dict) else {}
    want = set(include or ())
    parts = []
    if "prefix" in want:
        parts.append(doc.get("anchor"))
    if "main" in want:
        parts.append(text)
    if "postfix" in want and doc.get("postfix_enabled") is not False:
        parts.append(doc.get("postfix"))
    joined = " ".join(" ".join(str(p or "").split()) for p in parts).strip()
    if expand and joined:
        joined = " ".join(str(expand(joined)).split())
    if "variables" in want and resolve:
        joined = resolve(joined, doc.get("variables"))
    return " ".join(joined.split())


def is_this_video(result, path, slack_ms: int = 120_000) -> bool:
    """Whether the file under this name is the video the rating was given to. A rating is stamped with the time it was given, and a file is
    never made after the rating of it: one that is newer is another video that took the name."""
    at = result.get("rated_at")
    try:
        newer = at is None or path.stat().st_mtime * 1000 > at + slack_ms      # a rating with no time on it cannot say
    except OSError:
        return False
    return not newer


def scan(projects, expand=None, resolve=None, include=("main",)) -> list[dict]:
    """[{project, project_name, label, rating, media, caption}] for every rated result in these project documents.

    The caption is the prompt that made the result, built by `prompt_caption` from the parts in `include`.
    """
    out, seen = [], set()

    def take(doc, rating, media, caption, at=None, run=None):
        worked = bool(isinstance(media, dict) and media.get("steps"))
        label, media = label_of(rating), _media(media)
        if label is None or media is None:
            return
        key = (media["type"], media["subfolder"], media["filename"])
        if key in seen:
            return
        seen.add(key)
        out.append({"project": doc.get("id", ""), "project_name": doc.get("name", ""), "label": label, "rating": str(rating),
                    "media": media, "caption": prompt_caption(caption, doc, include, expand, resolve), "prompt_text": " ".join(str(caption or "").split()),
                    "rated_at": at if isinstance(at, (int, float)) else None,
                    "run": str(run or ""), "worked_on": worked or media["subfolder"].split("/")[0] in WORKED_ON})

    for doc in projects:
        if not isinstance(doc, dict):
            continue
        scenes = {s.get("id"): s for s in doc.get("scenes") or [] if isinstance(s, dict)}
        for sid, render in (doc.get("scene_renders") or {}).items():
            scene, render = scenes.get(sid) or {}, render if isinstance(render, dict) else {}
            rated = scene.get("rated") if isinstance(scene.get("rated"), dict) else {}
            take(doc, scene.get("rating"), render.get("media"), rated.get("text") or render.get("text") or scene.get("text"), rated.get("at"), render.get("promptId"))
        for sid, takes in (doc.get("scene_variants") or {}).items():
            for t in takes if isinstance(takes, list) else []:
                if isinstance(t, dict):
                    rated = t.get("rated") if isinstance(t.get("rated"), dict) else {}
                    take(doc, t.get("rating"), t.get("media"), rated.get("text") or t.get("text"), rated.get("at"), t.get("promptId"))
    return out


def once(found) -> list[dict]:
    """Without the upscaled or interpolated copy of a clip whose own video is in the list with the same rating: it would be learned from twice."""
    own = {(r["project"], r["run"], r["label"]) for r in found if r["run"] and not r["worked_on"]}
    return [r for r in found if not (r["worked_on"] and (r["project"], r["run"], r["label"]) in own)]
