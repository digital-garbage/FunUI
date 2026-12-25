"""The Story view: every scene's text as one box, cut by typed marker words.

`Scene.text` stays the truth (core/projects.py). A story is only a second way
to look at and edit the same scenes: `join` lays them out with a marker between
each, `split` reads that text back into scenes. Cut words are optional. Without
them, the prompt remains a single scene. A marker is a word the person types
(`qcut` by default); it is consumed on split, so a cut is never part of
any scene's text, and only typed words cut -- shortcut expansion happens later
(core/prompt_build.py) and never moves a boundary.

Lossless: split(join(scenes)) == scenes for any scenes that do not themselves
contain a marker word (an empty scene included -- "a qcut qcut b" is three
scenes, the middle one empty). The anchor is not part of the story; it has its
own field.
"""

from __future__ import annotations

import json
import re

from . import aside, config

DEFAULT_MARKERS = ["qcut"]
MAX_MARKER = 60


def markers() -> list[str]:
    try:
        data = json.loads(config.MARKERS_FILE.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            raise ValueError("it is not a list")
    except OSError:
        return list(DEFAULT_MARKERS)
    except ValueError as exc:
        aside.keep_copy(config.MARKERS_FILE, f"{exc}; the cut word is {DEFAULT_MARKERS[0]} until you set your own again", "cut words")
        return list(DEFAULT_MARKERS)
    return _clean(data)


def _clean(raw) -> list[str]:
    out = []
    for m in raw if isinstance(raw, list) else []:
        if not isinstance(m, str):
            continue
        m = " ".join(str(m).split())[:MAX_MARKER]
        if m and m.lower() not in (o.lower() for o in out):
            out.append(m)
    return out


def save_markers(raw) -> list[str]:
    """Save cut words. An empty list disables splitting."""
    if not isinstance(raw, list):
        raise ValueError("cut words must be a list")
    clean = _clean(raw)
    config.ROOT.mkdir(parents=True, exist_ok=True)
    tmp = config.MARKERS_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(clean, indent=2), encoding="utf-8")
    tmp.replace(config.MARKERS_FILE)
    return clean


def _pattern(words: list[str]):
    # Longest first so "scene cut" wins over "cut"; whole words only, so
    # "qcutting" is not a cut. Spaces in a marker can only match whitespace on the same line.
    alts = [r"[^\S\v\f\r\n\x1c-\x1e\u0085\u2028\u2029]+".join(map(re.escape, w.split()))
            for w in sorted(words, key=len, reverse=True)]
    return re.compile(r"(?<!\w)(?:" + "|".join(alts) + r")(?!\w)", re.IGNORECASE)


def split(text: str, words: list[str] | None = None) -> list[str]:
    chosen = markers() if words is None else words
    parts = _pattern(chosen).split(str(text or "")) if chosen else [str(text or "")]
    return [p.strip() for p in parts]


def join(scenes, words: list[str] | None = None) -> str:
    chosen = markers() if words is None else words
    if not chosen:
        return str(next(iter(scenes), "") or "").strip()
    return f"\n{chosen[0]}\n".join(str(s or "").strip() for s in scenes)
