"""The final cut: trimmed clips joined with their seams, mixed with extra audio and
overlays, into one file.

`build_filter` is pure: clips in, an ffmpeg `filter_complex` out, so what a render does
can be read and tested without running ffmpeg. `render` and `concat` run it.

Video: every clip is normalised to one canvas (xfade and concat need identical size, fps
and aspect), given its effects, then folded left to right with `xfade` (overlap) or
`concat` (hard cut), with black gaps where the editor left one. Audio: each clip's own
sound (a clip with none contributes silence, so one silent clip cannot sink the render)
follows the same fold, then extra tracks are delayed to their start and mixed in.
"""

from __future__ import annotations

import itertools
import math
import os
import time

from ..._core import media
from . import effects, files, overlays

#: Seam name (the editor's `video_transition`) -> ffmpeg xfade transition.
XFADE = {"crossfade": "fade", "fadeblack": "fadeblack", "wipeleft": "wipeleft",
         "wiperight": "wiperight", "dissolve": "dissolve"}

STEREO = "aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo"
RATE = 48000


class RenderError(Exception):
    """A render that cannot be made, in words for the person who pressed Render."""


def _f(value, default=0.0) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return default
    return default if v != v or v in (float("inf"), float("-inf")) else v


def _overlaps(prev: dict, clip: dict) -> bool:
    """Whether the seam after `prev` overlaps the two. One longer than either clip can not: it is a hard cut. A gap before the seam
    counts with `prev`."""
    td = _f(prev.get("tdur"))
    return (str(prev.get("transition") or "").strip() in XFADE and td > 0
            and _f(prev.get("dur")) + max(0.0, _f(prev.get("gap_after"))) > td and _f(clip.get("dur")) > td)


def build_filter(clips: list[dict], tracks: list[dict] | None = None, *, keep_original: bool = True,
                 base_input: int = 0, blank: dict | None = None, picture: bool = True) -> tuple[str, bool]:
    """-> (filter_complex, has_audio). Input i is clip i; extra audio track j is input
    `base_input + j`. With `blank`, input 0 is a plain colour source and there are no clips.
    Without `picture` only the sound is made, on the same clock.

    Raises RenderError when a clip cannot be made as asked (reverse too long)."""
    tracks = tracks or []
    parts: list[str] = []
    audio: str | None = None
    total = 0.01

    if blank:
        total = max(0.01, _f(blank.get("dur"), 0.01))
        parts.append("[0:v]format=yuv420p,setsar=1[vbase]")
    else:
        if not clips:
            raise RenderError("There is nothing to render: no clips, no overlays and no audio.")
        cw = int(_f(clips[0].get("w")) or 768)
        ch = int(_f(clips[0].get("h")) or 768)
        cw, ch = cw - cw % 2, ch - ch % 2          # yuv420p cannot be encoded at an odd size
        fps = _f(clips[0].get("fps")) or 25.0
        # Whole frames counted on the timeline's own clock: a clip of 4.3 s at 25 fps is 107 or 108 frames by where it stands, so the
        # picture never drifts from the sound, however many clips follow.
        frame_at = lambda t: math.floor(t * fps + 0.5 + 1e-6)                                    # noqa: E731
        whole = lambda start, dur: frame_at(start + dur) - frame_at(start)                      # noqa: E731
        frames = lambda start, dur: max(1, whole(start, dur))                                   # noqa: E731
        starts = _starts(clips)
        for i, c in enumerate(clips):
            dur = _f(c.get("dur"))
            try:
                vf = effects.clip_filters(c.get("fx") or {}, cw, ch, fps, dur)
            except ValueError as exc:
                raise RenderError(f"{_called(i, c)}: {exc}") from exc
            # One timebase for every clip: xfade refuses to join a concat result to a 1/fps stream.
            # `dur` of picture (hold the last frame if the file runs a little short, cut if
            # whole-frame rounding ran long), so seam offsets and the sound stay on one clock.
            fit = f",tpad=stop_mode=clone:stop_duration=1000,trim=end_frame={frames(starts[i], dur)},setpts=PTS-STARTPTS" if dur > 0 else ""
            parts.append(f"[{i}:v:0]{','.join(vf)}{fit},settb=AVTB[v{i}]")
            if keep_original:
                parts.append(_clip_audio(i, c, dur))
        acc_v, acc_a = "[v0]", "[a0]"
        acc_dur = _f(clips[0].get("dur"))
        laid = frames(starts[0], acc_dur)                  # the whole frames in the picture so far: a blend is counted in them, not in seconds
        for i in range(1, len(clips)):
            prev, dur_i = clips[i - 1], _f(clips[i].get("dur"))
            gap = _f(prev.get("gap_after"))
            if gap > 0.001:
                black = whole(acc_dur, gap)
                if black > 0:                              # a pause shorter than a frame adds a frame only where the clock comes to one: a frame each time would leave the sound behind
                    parts.append(f"color=c=black:s={cw}x{ch}:r={fps:g}:d={black / fps:.6f},format=yuv420p,setsar=1,settb=AVTB[vgap{i}]")
                    parts.append(f"{acc_v}[vgap{i}]concat=n=2:v=1:a=0[vcgap{i}]")
                    acc_v = f"[vcgap{i}]"
                    laid += black
                acc_dur += gap
                if keep_original:
                    parts.append(f"anullsrc=r={RATE}:cl=stereo:d={gap:.3f},{STEREO}[agap{i}]")
                    parts.append(f"{acc_a}[agap{i}]concat=n=2:v=0:a=1[acgap{i}]")
                    acc_a = f"[acgap{i}]"
            name = str(prev.get("transition") or "").strip()
            td = _f(prev.get("tdur"))
            blend = laid - frame_at(starts[i]) if _overlaps(prev, clips[i]) else 0
            if blend > 0:
                # Begins a quarter of a frame early, so it always has a frame of the first clip to begin on: xfade drops the second clip's picture
                # when the first one ends before the blend. The frames are then put back on the grid, so many blends add up to no drift.
                parts.append(f"{acc_v}[v{i}]xfade=transition={XFADE[name]}:duration={blend / fps:.6f}:"
                             f"offset={max(0.0, (laid - blend - 0.25) / fps):.6f},setpts=N/({fps:g}*TB)[vx{i}]")
                acc_v = f"[vx{i}]"
            else:                                          # no overlap, or one shorter than a frame
                parts.append(f"{acc_v}[v{i}]concat=n=2:v=1:a=0[vc{i}]")
                acc_v = f"[vc{i}]"
            laid += frames(starts[i], dur_i) - max(0, blend)
            if _overlaps(prev, clips[i]):
                acc_dur += dur_i - td
                if keep_original:
                    parts.append(f"{acc_a}[a{i}]acrossfade=d={td:.3f}[ax{i}]")
                    acc_a = f"[ax{i}]"
            else:
                acc_dur += dur_i
                if keep_original:
                    parts.append(f"{acc_a}[a{i}]concat=n=2:v=0:a=1[ac{i}]")
                    acc_a = f"[ac{i}]"
        end = max((_f(t.get("start_sec")) + _f(t.get("source_dur")) for t in tracks if t.get("extend_timeline")), default=0)
        tail = max(0.0, end - acc_dur)
        parts.append(f"{acc_v}tpad=stop_duration={tail:.6f}:color=black[vbase]" if tail else f"{acc_v}null[vbase]")
        total = max(0.01, acc_dur + tail)
        audio = acc_a if keep_original else None

    if not audio and any(t.get("extend_timeline") for t in tracks):
        parts.append(f"anullsrc=r={RATE}:cl=stereo:d={total:.3f},{STEREO}[abase]")
        audio = "[abase]"
    mix = [audio] if audio else []
    for j, t in enumerate(tracks):
        ms = int(max(0.0, _f(t.get("start_sec"))) * 1000)
        chain = (f"[{base_input + j}:a:0]{STEREO},{files.IN_PLACE},volume={max(0.0, _f(t.get('volume'), 1.0)):.3f}{_fades(t, total)}"
                 + (f",adelay={ms}|{ms}" if ms > 0 else ""))
        parts.append(f"{chain}[at{j}]")
        mix.append(f"[at{j}]")
    if not picture:
        parts = [p for p in parts if p.rsplit("[", 1)[1].startswith("a")]          # every label of sound starts with an a, every one of picture with a v
    if not mix:
        return ";".join(parts), False
    if len(mix) == 1:
        parts.append(f"{mix[0]}atrim=0:{total:.3f},asetpts=PTS-STARTPTS[aout]")
    else:
        parts.append("".join(mix) + f"amix=inputs={len(mix)}:normalize=0:duration=longest[amx]")
        parts.append(f"[amx]atrim=0:{total:.3f},asetpts=PTS-STARTPTS[aout]")
    return ";".join(parts), True


def _fades(track: dict, total: float) -> str:
    """The filters for a lane's own fade in and fade out, counted from the lane's start. The fade out ends where the lane is last
    heard: at its own end, or at the end of the render when it is longer."""
    fade_in, fade_out = max(0.0, _f(track.get("fade_in"))), max(0.0, _f(track.get("fade_out")))
    out = f",afade=t=in:st=0:d={fade_in:.3f}" if fade_in > 0.001 else ""
    if fade_out > 0.001:
        room = total - max(0.0, _f(track.get("start_sec")))
        own = _f(track.get("source_dur"))
        heard = min(own, room) if own > 0 else room
        if heard > 0:
            long = min(fade_out, heard)
            out += f",afade=t=out:st={heard - long:.3f}:d={long:.3f}"
    return out


def _clip_audio(i: int, clip: dict, dur: float) -> str:
    """The filter that makes clip i's sound: its own (volume, reversed with the picture), or silence."""
    if not clip.get("has_audio", True):
        return f"anullsrc=r={RATE}:cl=stereo:d={max(dur, 0.04):.3f},{STEREO}[a{i}]"
    fx = clip.get("fx") or {}
    after = ""
    if fx.get("reverse"):
        after += f",{files.REVERSED}"      # a reversed picture must not play its soundtrack forwards
    vol = _f(clip.get("volume"), 1.0)
    if abs(vol - 1.0) > 1e-3:
        after += f",volume={max(0.0, vol):.3f}"
    own = f"[{i}:a:0]{STEREO},{files.IN_PLACE}"
    if dur <= 0:
        return f"{own}{after}[a{i}]"
    # Exactly the picture's length: a short sound must not pull later clips early. Silence is joined on behind it rather than padded: a window
    # cut past the end of the sound holds no samples at all, and the filter that pads needs one to begin with.
    return (f"{own}[ao{i}];anullsrc=r={RATE}:cl=stereo:d={dur:.3f},{STEREO}[as{i}];"
            f"[ao{i}][as{i}]concat=n=2:v=0:a=1,atrim=0:{dur:.3f},asetpts=PTS-STARTPTS{after}[a{i}]")


def _live_tracks(project, clips_by_scene: dict, stretch=None) -> list[dict]:
    """The lanes that can sound: a clip's own lane goes quiet with its clip (excluded, or not in this cut), any other one when it lies wholly on
    left out clips."""
    def on_a_left_out_clip(t) -> bool:
        long = next((_f(t[key]) for key in ("source_dur", "pinned_dur") if t.get(key) is not None), 0.0)
        if stretch is None or long <= 0 or (t.get("kind") == "separated" and t.get("scene_id")):
            return False
        start = max(0.0, _f(t.get("start_sec")))
        a, b = stretch(start, start + long)
        return b - a <= 1e-6
    return [t for t in project.audio_tracks
            if (t.get("kind") != "separated" or not t.get("scene_id") or t["scene_id"] in clips_by_scene) and not on_a_left_out_clip(t)]


def _starts(clips: list[dict]) -> list[float]:
    """Where each clip begins in THIS render: the same clock build_filter keeps (gaps add, a seam that overlaps takes its length back)."""
    out, acc = [], 0.0
    for i, c in enumerate(clips):
        dur = _f(c.get("dur"))
        if i == 0:
            at, acc = 0.0, dur
        else:
            prev = clips[i - 1]
            gap = _f(prev.get("gap_after"))
            if gap > 0.001:
                acc += gap
            td = _f(prev.get("tdur"))
            if _overlaps(prev, c):
                at, acc = max(0.0, acc - td), acc + dur - td
            else:
                at, acc = acc, acc + dur
        out.append(at)
    return out


def _on_the_cut(clips: list[dict], starts: list[float], half: bool = False):
    """-> a function that takes a stretch of the timeline (start, end) to where it is in this render. The timeline shows clips end to end
    with the left out ones among them, while in the render a blended seam takes its length back and left out clips take no time: a title
    or a sound stays with the picture it was put on. The last clip says how many seconds of left out clips come after it (`left_after`). With `half`, what
    ends on one clip of a blend and what begins on the other change over in the middle of it (titles, which would lie on each other there).
    Clips that do not say where the timeline has them (`at`) leave times as they are."""
    if not clips or any(c.get("at") is None for c in clips):
        return lambda a, b: (a, b)
    at = [_f(c["at"]) for c in clips]

    def moved(t: float, i: int) -> float:
        if i < 0:
            return starts[0]                               # in a left out clip before the first one
        inside, own = t - at[i], _f(clips[i].get("dur")) + max(0.0, _f(clips[i].get("gap_after")))
        if i + 1 < len(clips):                             # past this clip and its pause: in a left out clip, so where the next one begins
            inside = min(inside, own)
        elif inside > own:                                 # past the last one: the left out clips after it take no time, what lies behind them does
            inside = own + max(0.0, inside - own - max(0.0, _f(clips[i].get("left_after"))))
        return starts[i] + max(0.0, inside)

    def blend(i: int) -> float:
        """How long clip i and the next one are both in the picture."""
        return _f(clips[i].get("tdur")) if 0 <= i < len(clips) - 1 and _overlaps(clips[i], clips[i + 1]) else 0.0

    def stretch(a: float, b: float) -> tuple[float, float]:
        first = max((i for i, x in enumerate(at) if x <= a + 1e-6), default=-1)
        last = max((i for i, x in enumerate(at) if x < b - 1e-6), default=-1)
        last = max(first, last)
        begin, end = moved(a, first), moved(b, last)
        if half and end - begin > 1e-6:
            late = max(begin, starts[first] + blend(first - 1) / 2) if first >= 0 else begin
            early = min(end, starts[last + 1] + blend(last) / 2) if blend(last) else end
            if early - late > 1e-6:
                return late, early
        return begin, end
    return stretch


def _moved_overlays(tracks: list[dict], stretch) -> list[dict]:
    """The overlays at their place in the render, without those that lie wholly on left out clips."""
    out = []
    for ov in tracks:
        start = max(0.0, _f(ov.get("start_sec")))
        a, b = stretch(start, start + _f(ov.get("duration_sec")))
        if b - a > 1e-6 or _f(ov.get("duration_sec")) <= 0:
            out.append({**ov, "start_sec": a, "duration_sec": max(0.0, b - a)})
    return out


def _clip_starts(clips: list[dict]) -> dict:
    """The same by scene."""
    return {c["scene_id"]: at for c, at in zip(clips, _starts(clips)) if c.get("scene_id")}


def _audio_tracks(project, clips_by_scene: dict, resolve, starts: dict | None = None, stretch=lambda a, b: (a, b)) -> list[dict]:
    """The project's extra audio lanes as {path, start_sec, volume[, source_in, source_dur]}.

    A "separated" lane is a clip's own sound pulled onto a lane: it plays the audio pinned at
    separation time (so a later regeneration of the picture keeps the old sound), else the
    clip's file. A lane whose file cannot be found is left out."""
    out = []
    for t in _live_tracks(project, clips_by_scene, stretch):
        fades = {key: t[f"{key}_sec"] for key in ("fade_in", "fade_out") if t.get(f"{key}_sec")}
        separated = t.get("kind") == "separated" or (t.get("scene_id") and not t.get("media_ref")
                                                    and t.get("kind") != "overlay")
        start, vol = stretch(_f(t.get("start_sec")), _f(t.get("start_sec")))[0], _f(t.get("volume"), 1.0)
        if separated and starts and t.get("scene_id") in starts:       # a separated lane rides its clip: where the clip is in this render, plus how far it was slid
            start = max(0.0, starts[t["scene_id"]] + _f(t.get("offset_sec")))
        if separated or t.get("kind") == "detached":
            clip = clips_by_scene.get(t.get("scene_id")) or {}
            path = None
            pinned = t.get("pinned_media") if isinstance(t.get("pinned_media"), dict) else None
            if pinned and pinned.get("filename"):
                path = files.comfy_path(pinned["filename"], pinned.get("subfolder") or "", pinned.get("type") or "output")
            ref = t.get("pinned_bin_ref")
            if (not path or not os.path.isfile(path)) and isinstance(ref, str) and media.is_id(ref):
                found = media.path_for(ref)
                path = str(found) if found else None
            if (not path or not os.path.isfile(path)) and clip:
                path = resolve(clip)
            if not path or not os.path.isfile(path) or not files.has_audio(path):
                continue
            src_in = t.get("pinned_in_sec", t.get("source_in_sec"))
            src_dur = t.get("pinned_dur", t.get("source_dur"))
            entry = {"path": path, "start_sec": start, "volume": vol, **fades,
                     "source_in": _f(src_in if src_in is not None else clip.get("in")),
                     "source_dur": _f(src_dur if src_dur is not None else clip.get("dur"))}
            if not separated:
                entry["extend_timeline"] = True
            out.append(entry)
            continue
        ref = t.get("media_ref")
        found = media.path_for(ref) if isinstance(ref, str) and media.is_id(ref) else None
        if found is None or not files.has_audio(str(found)):
            continue
        entry = {"path": str(found), "start_sec": start, "volume": vol, **fades}
        if t.get("source_in_sec") is not None and t.get("source_dur") is not None:
            entry.update(source_in=_f(t["source_in_sec"]), source_dur=_f(t["source_dur"]))
        elif fades.get("fade_out"):                        # a lane with no recorded length: the fade out needs the file's own
            entry.update(source_in=0.0, source_dur=files.duration(str(found), sound=True) or 0.0)
        out.append(entry)
    return out


def _file_seconds(t: dict):
    """The length of a lane's own file, for a lane whose editor never recorded one."""
    ref = t.get("media_ref")
    found = media.path_for(ref) if isinstance(ref, str) and media.is_id(ref) else None
    return files.duration(str(found), sound=True) if found else None


def _track_end(t: dict, probed=None) -> float:
    start = _f(t.get("start_sec"))
    for key in ("source_dur", "pinned_dur"):
        if t.get(key) is not None:
            return start + _f(t[key])
    return start + (probed if probed else 1.0)


def graphics_duration(project) -> float:
    """How long the audio lanes and overlays run: the length of a render with no clips."""
    end = 0.0
    for ov in project.overlay_tracks:
        end = max(end, _f(ov.get("start_sec")) + _f(ov.get("duration_sec")))
    for t in _live_tracks(project, {}):       # only reached with no clips: a clip's own lane has nothing to sound over
        end = max(end, _track_end(t, _file_seconds(t)))
    return max(end, 0.01)


def has_graphics(project) -> bool:
    return bool(_live_tracks(project, {})) or any(_f(ov.get("duration_sec")) > 0 for ov in project.overlay_tracks)


_stamp_n = itertools.count()


def _stamp() -> str:
    """Unique per job: two jobs in one second must not write the same file."""
    return f"{time.time_ns()}_{next(_stamp_n)}"


def _clip_spec_ok(c) -> bool:
    return isinstance(c, dict) and (c.get("bin_media_ref") or c.get("filename"))


def export_canvas(project, clips: list[dict], paths: list[str], fallback: tuple[int, int]) -> tuple[int, int]:
    """The size the final render is made at: the real resolution of the clip the person chose
    (default: the first), never the project's Width x Height unless asked for -- a project
    setting must not rescale the material."""
    choice = getattr(project, "export_size_from", "") or ""
    if choice == "project":
        return fallback
    idx = next((i for i, c in enumerate(clips) if choice and c.get("scene_id") == choice), 0)
    got = files.dimensions(paths[idx])
    if got:
        return got
    return int(_f(clips[idx].get("w")) or fallback[0]), int(_f(clips[idx].get("h")) or fallback[1])


def _own_size(project, size) -> tuple[int, int]:
    """The project's size: Width x Height as the app shows them, else what the project file holds."""
    if isinstance(size, list) and len(size) == 2 and all(isinstance(n, int) and not isinstance(n, bool) and 1 <= n <= 16384 for n in size):
        return size[0], size[1]
    return int(project.width or 768), int(project.height or 512)


def render(project, clips: list[dict], real_fps: bool = False, sound_only: bool = False, size=None) -> dict:
    """Run the final render: -> {"media": {...temp file...}, "clips": n}. Blocking: call it off the event loop.
    `real_fps`: play at the fastest rate the clip files really run at, not the project's frame rate. `sound_only`: the same sound, as an audio file without a picture.
    `size`: [width, height] the project generates at."""
    clips = [c for c in clips if _clip_spec_ok(c)] if isinstance(clips, list) else []
    blank = not clips
    if blank and not has_graphics(project):
        raise RenderError("Nothing to render: add overlays, audio, or generated clips.")
    (cw, ch), fps = _own_size(project, size), float(project.frame_rate or 25)
    paths: list[str] = []
    for i, c in enumerate(clips):
        try:
            paths.append(files.clip_path(c))
        except files.ClipError as exc:
            raise RenderError(f"{_called(i, c)}: {exc}") from exc
    if clips:
        cw, ch = export_canvas(project, clips, paths, (cw, ch))
        for c in clips:
            c["w"], c["h"] = cw, ch                 # build_filter reads the canvas off the clips
        fps = _f(clips[0].get("fps")) or fps
        real = [r for r in (files.rate(p) for p in paths) if r > 0] if real_fps else []
        if real:                                    # what the files really run at (interpolated renders are faster than the project's setting); only when asked for; the fastest wins so none is thinned
            fps = max(real)
            for c in clips:
                c["fps"] = fps
        for c in clips:
            if 0 < _f(c.get("dur")) < 1.0 / fps:        # a window that holds no whole frame shows one
                c["dur"] = 1.0 / fps
        for i, (c, p) in enumerate(zip(clips, paths)):
            c["has_audio"] = files.has_audio(p)
            have, want = files.duration(p), _f(c.get("dur"))
            have = None if have is None else have - _f(c.get("in"))
            if have is not None and want > 0 and have < want - max(0.5, 0.1 * want):
                raise RenderError(f"{_called(i, c)} has {max(have, 0):.1f}s of picture where the timeline "
                                  f"expects {want:.1f}s: {_mend(c)}, then render.")
        blank_canvas = None
    else:
        cw, ch = cw - cw % 2, ch - ch % 2
        blank_canvas = {"w": cw, "h": ch, "fps": fps, "dur": graphics_duration(project)}
    try:
        ffmpeg = files.ffmpeg()
        tempdir = os.path.dirname(files.temp_file("x"))
    except files.ClipError as exc:
        raise RenderError(str(exc)) from exc

    by_scene = {c["scene_id"]: c for c in clips if c.get("scene_id")}
    stretch = _on_the_cut(clips, _starts(clips))
    tracks = _audio_tracks(project, by_scene, files.clip_path, _clip_starts(clips), stretch) if clips or project.audio_tracks else []
    keep = not blank

    if sound_only and not tracks and not (keep and any(c["has_audio"] and _f(c.get("volume"), 1.0) > 0 for c in clips)):
        raise RenderError("There is no sound on the timeline to save.")

    def image_path(ref):
        found = media.path_for(ref) if isinstance(ref, str) and media.is_id(ref) else None
        return str(found) if found else None

    # Sizes of overlays are in the project's own pixels, as the monitor shows them: carried to the size this render is made at.
    shown = [] if sound_only else _moved_overlays(project.overlay_tracks, _on_the_cut(clips, _starts(clips), half=True))
    drawn, pictures = overlays.prepare(shown, project.overlay_lanes, tempdir=tempdir, scale=cw / max(1, int(project.width or 768)),
                                       image_path=image_path)
    if blank and not tracks and not drawn:
        raise RenderError("Nothing to render: the timeline's audio or overlay source files are missing or have no usable streams.")

    cmd = [ffmpeg, "-y"]
    if blank:
        cmd += ["-f", "lavfi", "-i", f"color=c=black:s={cw}x{ch}:r={fps:g}:d={blank_canvas['dur']:.3f}"]
    else:
        for c, path in zip(clips, paths):
            if c.get("in") is not None:
                cmd += ["-ss", f"{_f(c['in']):.3f}"]
            if _f(c.get("dur")) > 0:
                cmd += ["-t", f"{_f(c['dur']):.3f}"]
            cmd += ["-i", path]
    base = 1 if blank else len(clips)
    for t in tracks:
        if t.get("source_in") is not None:
            cmd += ["-ss", f"{t['source_in']:.3f}", "-t", f"{t['source_dur']:.3f}"]
        cmd += ["-i", t["path"]]

    warnings = []
    if len(drawn) < len(shown):
        warnings.append(f"{len(shown) - len(drawn)} overlay(s) left out: their picture is gone from the media library.")
    unread = sorted({ch for ov in drawn for ch in ov.get("missing") or ()})
    if unread:
        warnings.append(f"Overlay text: no font on this computer has {' '.join(unread[:10])}, so the video shows empty boxes there. "
                        "Install a font with these characters, or change the text.")
    fonts = sorted({ov["font_gone"] for ov in drawn if ov.get("font_gone")})
    if fonts:
        warnings.append(f"Overlay text: this computer has no {', '.join(fonts)} font, so another one is used in the video.")
    live = len(_live_tracks(project, by_scene, stretch))
    if len(tracks) < live:
        warnings.append(f"{live - len(tracks)} audio lane(s) left out: their file is gone or has no sound.")
    for ov, path in zip(drawn, pictures):
        cmd += [*overlays.read_args(ov), "-i", path]
    graph, has_audio = build_filter(clips, tracks, keep_original=keep, base_input=base, blank=blank_canvas, picture=not sound_only)
    lines = graph.split(";") if graph else []
    labels = [f"[{base + len(tracks) + i}:v:0]" for i in range(len(pictures))]
    head, cmd = cmd, []
    if not sound_only:
        ov_lines, final = overlays.composite("[vbase]", drawn, canvas_w=cw, image_labels=labels)
        lines += [*ov_lines, f"{final}null[vout]"]
        cmd += ["-map", "[vout]", "-c:v", "libx264", "-crf", files.REENCODE_CRF, "-pix_fmt", "yuv420p", *files.COLOURS]
    if has_audio:
        cmd += ["-map", "[aout]", "-c:a", "aac", "-b:a", "192k"]
    name = f"funui_final_{_stamp()}.{'m4a' if sound_only else 'mp4'}"
    out = os.path.join(tempdir, name)
    cmd += ["-movflags", "+faststart", out]
    done = False
    try:
        with files.graph_args(";".join(lines)) as picture:
            files.run(head + picture + cmd)
        done = True
    except files.ClipError as exc:
        raise RenderError(f"ffmpeg could not make the render: {exc}") from exc
    finally:                                              # half a video and the drawn texts take room nobody can use
        _remove([p for p in pictures if os.path.basename(p).startswith(overlays.TEXT_PNG)] + ([] if done else [out]))
    return {"media": {"filename": name, "subfolder": "", "type": "temp", "kind": "audio" if sound_only else "videos"},
            "clips": len(clips) or 1, "warnings": warnings}


def _called(i: int, clip: dict) -> str:
    """A clip by the name the app shows for it. Its place in the list counts only the clips that render, so the app says which scene it is."""
    return f"Scene {int(clip['scene_no'])}" if _f(clip.get("scene_no")) >= 1 else f"Clip {i + 1}"


def _mend(clip: dict, first: str = "g") -> str:
    """What to do about a clip shorter than its place: one from the media bin cannot be generated."""
    return f"{'M' if first == 'G' else 'm'}ake the clip shorter on the timeline" if clip.get("bin_media_ref") else f"{first}enerate it again"


def _remove(paths) -> None:
    for p in paths:
        try:
            os.remove(p)
        except OSError:
            pass


def concat(clips: list[dict]) -> dict:
    """Hard-cut the trimmed clips together with no effects, seams or extra audio (the selection
    export): -> {"media": {...}, "clips": n}. Blocking."""
    clips = [c for c in clips if _clip_spec_ok(c)] if isinstance(clips, list) else []
    if not clips:
        raise RenderError("There is nothing to export.")
    stamp = _stamp()
    parts, lengths, whole = [], [], None
    try:
        for i, c in enumerate(clips):
            out = files.temp_file(f"funui_seg_{stamp}_{i}.mp4")
            src = files.clip_path(c)
            parts.append(out)
            files.trim(src, out, c.get("in"), c.get("dur"), volume=_f(c.get("volume"), 1.0))
            got, want = files.duration(out), _f(c.get("dur"))
            if got is not None and (got <= 0 or (want > 0 and got < want - max(0.5, 0.1 * want))):
                raise files.ClipError(
                    f"{_called(i, c)} has {got:.1f}s of picture where the timeline expects {want:.1f}s: "
                    f"its render is shorter than the window cut from it (or the window starts past "
                    f"its end). {_mend(c, 'G')}, then export.")
            lengths.append(want or got or 0.0)
        sound = [files.has_audio(p) for p in parts]
        name = f"funui_export_{stamp}.mp4"
        out = whole = files.temp_file(name)
        if len(parts) == 1:
            os.replace(parts[0], out)
        else:
            # Joined as the final cut joins: every part fitted to the first one's size and rate, so none is stretched or runs long.
            w, h = files.dimensions(parts[0]) or (int(_f(clips[0].get("w")) or 768), int(_f(clips[0].get("h")) or 512))
            fps = files.rate(parts[0]) or 25.0
            graph, has_audio = build_filter([{"w": w, "h": h, "fps": fps, "dur": d, "has_audio": s} for d, s in zip(lengths, sound)],
                                            keep_original=any(sound))
            cmd = [files.ffmpeg(), "-y"]
            for p in parts:
                cmd += ["-i", p]
            rest = ["-map", "[vbase]"] + (["-map", "[aout]", "-c:a", "aac", "-b:a", "192k"] if has_audio else [])
            with files.graph_args(graph) as picture:
                files.run(cmd + picture + rest + ["-c:v", "libx264", "-crf", files.REENCODE_CRF, "-pix_fmt", "yuv420p", *files.COLOURS, "-movflags", "+faststart", out])
            _remove(parts)
    except files.ClipError as exc:
        _remove(parts + ([whole] if whole else []))
        raise RenderError(str(exc)) from exc
    return {"media": {"filename": name, "subfolder": "", "type": "temp", "kind": "videos"}, "clips": len(clips)}
