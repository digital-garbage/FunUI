// The project as lanes of clips: what the timeline stage draws. Pure.
import { segments, isVideoClip, isPicture, isSubclip, ownerOf, effFps } from "../../shell/scenes.js";
import { mood } from "../../shell/mood.js";
import { names, bin } from "../../shell/bin.js";

export { mood };

/** A small still of a picture render, from the render module's poster route. */
const stillOf = (m, run) => `/fun/api/m/render/poster?filename=${encodeURIComponent(m.filename)}&subfolder=${encodeURIComponent(m.subfolder || "")}&type=${encodeURIComponent(m.type || "output")}${run ? `&v=${encodeURIComponent(run)}` : ""}`;       // `run`: the run that made the file, so a reused file name is not answered from the browser's cache

const thumbOf = (id) => `/fun/api/media/${encodeURIComponent(id)}/thumb`;
const RATED = { liked: { text: "★", title: "Rated: liked" }, disliked: { text: "✕", title: "Rated: disliked" } };

/** The clip's own sound, where it has one on this track: not when it went to a track of its own or was taken out. */
function soundOf(sc, render, dur) {
  if (sc.audio_separated || sc.audio_volume === 0) return undefined;
  const m = render && render.media;
  const query = isVideoClip(sc) ? sc.source.media_ref && { bin: sc.source.media_ref }
    : m && !isPicture(m.filename) && { filename: m.filename, subfolder: m.subfolder || "", type: m.type || "output", ...(render.promptId ? { v: render.promptId } : {}) };
  if (!query) return undefined;
  const volume = Math.min(1, sc.audio_volume != null ? +sc.audio_volume : 1);
  return { query, dur, from: (isVideoClip(sc) ? 0 : render.inSec || 0) + (sc.source_in || 0), reverse: Boolean((sc.effects || {}).reverse), gain: volume < 1 ? () => volume : undefined };
}

const first = (t) => { const line = (t || "").split("\n")[0] || ""; return line.length > 200 ? `${line.slice(0, 200)}…` : line; };

export function videoLane(p, picked, focus, actions = () => [], tags = () => []) {
  const renders = p.scene_renders || {};
  return {
    id: "video", label: "Video 1", kind: "video", reorder: true, nudge: true, slip: true,
    clips: segments(p).map((seg) => {
      if (seg.kind === "gap") return { id: seg.id, start: seg.start, dur: seg.dur, title: "pause", ghost: true };
      const sc = seg.scene;
      const rendered = Boolean(renders[sc.id]), file = isVideoClip(sc) && sc.source.media_ref;
      const gone = Boolean(file) && bin.version > 0 && !names.has(file);       // the bin was looked at and it is not there
      return {
        id: sc.id, start: seg.start, dur: seg.dur, trim: true,
        sound: gone ? undefined : soundOf(sc, renders[sc.id], seg.dur),
        rating: mood(sc.rating) || undefined,
        head: [isVideoClip(sc) ? { text: "▶ video", title: "A video from the media bin: it plays as it is, and Generate skips it" } : rendered ? { text: "✓", title: "Generated" } : { text: "◌", title: "Not generated yet" },
          ...[["first_frame", "◧", "First frame: the clip starts with this picture"], ["last_frame", "◨", "Last frame: the clip ends on this picture"], ["source_image", "◐", "Aspect ratio source: a picture sets this scene's shape"]].filter(([key]) => sc[key] && !isVideoClip(sc)).map(([, text, title]) => ({ text, title })),
          ...((sc.guide_frames || []).length && !isVideoClip(sc) ? [{ text: `▣${sc.guide_frames.length}`, title: `Guide frames: the clip passes through ${sc.guide_frames.length} picture${sc.guide_frames.length === 1 ? "" : "s"}` }] : []), `${seg.dur.toFixed(1)}s`, ...(RATED[mood(sc.rating)] ? [RATED[mood(sc.rating)]] : []), ...tags(sc)],
        thumbs: renders[sc.id] && renders[sc.id].media && isPicture(renders[sc.id].media.filename) ? [stillOf(renders[sc.id].media, renders[sc.id].promptId)]       // a picture render shows as that picture
          : gone ? undefined : file ? [thumbOf(file)] : sc.first_frame || sc.source_image ? [thumbOf(sc.first_frame || sc.source_image)] : undefined,       // else the picture it starts from, or the one that gives its shape
        title: (gone ? "(file deleted from the bin)" : file && names.get(file)) || first(sc.text) || (isVideoClip(sc) ? "Video clip" : "") || (isSubclip(sc) ? first((ownerOf(p, sc) || {}).text) : "") || "(empty scene)",       // a cut is part of the scene it was cut from
        selected: picked.includes(sc.id), focus: sc.id === focus, excluded: Boolean(sc.excluded),
        actions: actions(sc),
      };
    }),
  };
}

/** Frames at `sec` into scene `sc`, for Split. */
export const framesAt = (sc, p, sec) => Math.round(sec * effFps(sc, p));
