"""Projects from before videos had a row of their own.

A scene used to be its clip on the timeline as well: its trims, cuts, effects, sound and pauses were fields of the scene. Now a scene is
only the plan, and what plays is a list of videos with a place in time each (`video_clips`). `split` turns an older project into that:
every clip that had something to play becomes a video where it stood, and every generated clip with all its cuts becomes one scene.
"""

from __future__ import annotations

#: Fields of a scene that belonged to its clip.
CLIP_FIELDS = ("transition_frames", "video_transition", "effects", "audio_volume", "audio_separated", "gen_unit_id", "cut_offset_frames",
               "reused", "source_in", "source_dur", "gap_after_sec", "removed_from_plan")


def _n(value, default=0.0) -> float:
    ok = isinstance(value, (int, float)) and not isinstance(value, bool) and value == value and abs(value) < 1e9
    return float(value) if ok else default


def _d(value) -> dict:
    return value if isinstance(value, dict) else {}


def _l(value) -> list:
    return [x for x in value if isinstance(x, dict)] if isinstance(value, list) else []


def _own(scene, key, mode, fallback):
    """A length or rate: the scene's own when it says so, else the project's."""
    return int(_n(scene.get(key), fallback)) or fallback if scene.get(mode) in ("timeline", "custom") and scene.get(key) is not None else fallback


def clip_id(scene_id) -> str:
    """The id of the video made from a scene's clip: the same one however often the file is read."""
    return f"v_{scene_id}"[:64]


def split(doc: dict) -> dict:
    """`doc` with its videos apart from its scenes. A project that has them already is answered as it is."""
    if "video_clips" in doc or not isinstance(doc.get("scenes"), list):
        return doc
    frames_all, fps_all = int(_n(doc.get("num_frames_per_scene"))) or 97, int(_n(doc.get("frame_rate"))) or 25
    scenes, renders = _l(doc["scenes"]), _d(doc.get("scene_renders"))
    if doc.get("timeline_manually_ordered") is True and isinstance(doc.get("timeline_order"), list):
        place = {sid: i for i, sid in enumerate(x for x in doc["timeline_order"] if isinstance(x, str))}
        scenes = sorted(scenes, key=lambda s: place.get(s["id"], len(place)) if isinstance(s.get("id"), str) else len(place))          # the scenes keep the numbers they had on the timeline

    def length(s):
        return _own(s, "frames", "frames_mode", frames_all)

    def rate(s):
        return _own(s, "fps", "fps_mode", fps_all)

    is_file = lambda s: _d(s.get("source")).get("type") == "video"                          # noqa: E731
    first = {}
    for s in scenes:
        first.setdefault(str(s.get("id") or ""), s)

    def unit_of(s):
        """The clip it is a cut of. Two scenes that a hand-edited file gave one id stay two."""
        if isinstance(s.get("gen_unit_id"), str) and s["gen_unit_id"]:
            return s["gen_unit_id"]
        return s["id"] if isinstance(s.get("id"), str) and s["id"] and first[s["id"]] is s else id(s)

    units: dict = {}
    for s in scenes:
        if not is_file(s) and s.get("reused") is not True:
            units.setdefault(unit_of(s), []).append(s)
    root_of = {}
    for unit, group in units.items():
        root = next((s for s in group if not _n(s.get("cut_offset_frames")) > 0), group[0])
        root_of.update({id(s): root for s in group})

    clips, at, where = [], 0.0, {}
    for s in scenes:
        render = _d(renders.get(s.get("id"))) if isinstance(s.get("id"), str) else {}
        own, made = s.get("source_dur"), render.get("durationSec")
        if made is not None and not is_file(s) and own is None and s.get("frames_mode", "project") == "project":
            dur = _n(made)
        elif is_file(s) and own is not None:
            dur = _n(own)
        else:
            dur = length(s) / rate(s)
        ref = _d(s.get("source")).get("media_ref") if is_file(s) else None
        media = render.get("media") if not is_file(s) else None
        if isinstance(s.get("id"), str) and dur > 0:
            where[s["id"]] = (at, dur, s, render)
            if ref or (isinstance(media, dict) and media.get("filename")):
                root = root_of.get(id(s))
                clips.append({"id": clip_id(s["id"]), "scene_id": root.get("id") if root else None, "start_sec": at, "dur_sec": dur,
                              "in_sec": _n(s.get("source_in")) + (0.0 if ref else _n(render.get("inSec"))), "media_ref": ref or None, "media": media if not ref else None,
                              "promptId": render.get("promptId") if not ref else None, "fps": rate(s) if s.get("fps_mode") in ("timeline", "custom") else None,
                              "effects": s.get("effects"), "video_transition": s.get("video_transition"), "transition_frames": s.get("transition_frames"),
                              "audio_volume": 0.0 if s.get("audio_separated") is True else s.get("audio_volume", 1.0),
                              "excluded": s.get("excluded") is True and s.get("removed_from_plan") is not True})
        at += max(0.0, dur) + max(0.0, _n(s.get("gap_after_sec")))

    plan, kept = [], {}
    for unit, group in units.items():
        root = root_of[id(group[0])]
        new = {k: v for k, v in root.items() if k not in CLIP_FIELDS}
        total = sum(length(s) for s in group) - (len(group) - 1)                            # as one Generate made it: each cut shared a frame
        if len(group) > 1 or root.get("frames_mode") == "timeline":
            new.update({"frames_mode": "project"} if total == frames_all else {"frames_mode": "custom", "frames": total})
        if root.get("fps_mode") == "timeline":
            new["fps_mode"] = "custom"
        new["excluded"] = all(s.get("excluded") is True for s in group)
        plan.append(new)
        render = _d(renders.get(root.get("id"))) if isinstance(root.get("id"), str) else {}
        if render:
            takes = _l(_d(doc.get("scene_variants")).get(root["id"]))
            whole = next((_n(t.get("secs")) for t in takes if t.get("secs") and _d(t.get("media")).get("filename") == _d(render.get("media")).get("filename")), 0.0)
            whole = whole or (_n(render.get("durationSec")) if len(group) == 1 else 0.0) or total / rate(root)
            kept[root["id"]] = {**{k: v for k, v in render.items() if k != "inSec"}, "durationSec": whole,
                                **({"frames": total} if abs(whole - total / rate(root)) < 0.15 * whole else {})}      # else it was made at another length than the plan says now
    for clip in clips:                                                                      # how long its file is, so an edge can be pulled out again
        whole = kept.get(clip["scene_id"]) or {}
        if clip["media"] and _d(whole.get("media")).get("filename") == clip["media"].get("filename"):
            clip["file_sec"] = max(whole["durationSec"], clip["in_sec"] + clip["dur_sec"])
    out = {k: v for k, v in doc.items() if k not in ("timeline_order", "timeline_manually_ordered")}
    out.update(scenes=plan, video_clips=clips, scene_renders=kept, audio_tracks=[_free(t, where) for t in _l(doc.get("audio_tracks"))])
    shown = {c["id"] for c in clips}
    if out.get("export_size_from") not in ("", "project", None):
        out["export_size_from"] = clip_id(out["export_size_from"]) if clip_id(out["export_size_from"]) in shown else ""
    return out


def _free(track: dict, where: dict) -> dict:
    """A sound that was tied to its clip, as one of its own where it is heard now."""
    if track.get("kind") != "separated" and not (track.get("scene_id") and not track.get("media_ref") and track.get("kind") not in ("overlay", "detached")):
        return track
    owner = track.get("scene_id")
    begin, long, scene, render = where.get(owner) if isinstance(owner, str) and owner in where else (None, 0.0, {}, {})
    start = _n(track.get("start_sec")) if track.get("start_sec") is not None or begin is None else max(0.0, begin + _n(track.get("offset_sec")))
    first = track.get("pinned_in_sec", track.get("source_in_sec"))
    first = _n(first) if first is not None else _n(render.get("inSec")) + _n(scene.get("source_in"))
    dur = _n(track.get("pinned_dur", track.get("source_dur"))) or long
    ref = track.get("pinned_bin_ref") or (_d(scene.get("source")).get("media_ref") if _d(scene.get("source")).get("type") == "video" else None)
    new = {k: v for k, v in track.items() if k not in ("scene_id", "pinned_in_sec", "pinned_dur", "full_dur", "user_dur", "offset_sec")}
    new.update(kind="detached", start_sec=start, source_in_sec=first, source_dur=dur, source_end_sec=first + max(dur, _n(track.get("full_dur"))),
               pinned_bin_ref=ref, pinned_media=track.get("pinned_media") or (None if ref else render.get("media")))
    return new
