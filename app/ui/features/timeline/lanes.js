// The project as lanes of clips: what the timeline stage draws. Pure.
import { isPicture, plan, sceneNo } from "../../shell/scenes.js";
import { clipsOf, dividerAt, roomOf } from "../../shell/clips.js";
import { takeOfClip } from "../../shell/takes.js";
import { mood } from "../../shell/mood.js";
import { names, bin } from "../../shell/bin.js";

export { mood };

/** A small still of a picture render, from the render module's poster route. */
const stillOf = (m, run) => `/fun/api/m/render/poster?filename=${encodeURIComponent(m.filename)}&subfolder=${encodeURIComponent(m.subfolder || "")}&type=${encodeURIComponent(m.type || "output")}${run ? `&v=${encodeURIComponent(run)}` : ""}`;       // `run`: the run that made the file, so a reused file name is not answered from the browser's cache

const thumbOf = (id) => `/fun/api/media/${encodeURIComponent(id)}/thumb`;
const RATED = { liked: { text: "★", title: "Rated: liked" }, disliked: { text: "✕", title: "Rated: disliked" } };

/** A video's own sound, where it has one on this track: not when it was taken to a track of its own. */
function soundOf(k) {
  if (k.audio_volume === 0) return undefined;
  const m = k.media;
  const query = k.media_ref ? { bin: k.media_ref }
    : m && !isPicture(m.filename) && { filename: m.filename, subfolder: m.subfolder || "", type: m.type || "output", ...(k.promptId ? { v: k.promptId } : {}) };
  if (!query) return undefined;
  const volume = Math.min(1, k.audio_volume != null ? +k.audio_volume : 1);
  return { query, dur: k.dur_sec, from: k.in_sec, reverse: Boolean((k.effects || {}).reverse), gain: volume < 1 ? () => volume : undefined };
}

const first = (t) => { const line = (t || "").split("\n")[0] || ""; return line.length > 200 ? `${line.slice(0, 200)}…` : line; };

/** What plays: every video at its own place. */
export function videoLane(p, picked, focus, actions = () => [], tags = () => []) {
  return {
    id: "video", label: "Video 1", kind: "video", move: true, slip: true, insertAt: (ids, sec, reach) => dividerAt(p, sec, reach, ids),
    clips: clipsOf(p).map((k) => {
      const file = k.media_ref, gone = Boolean(file) && bin.version > 0 && !names.has(file);       // the bin was looked at and it is not there
      const take = takeOfClip(p, k), rating = take && take.holder.rating, no = take && take.scene ? sceneNo(p, take.scene.id) : 0;
      return {
        id: k.id, start: k.start_sec, dur: k.dur_sec, trim: true, room: roomOf(p, k),
        sound: gone ? undefined : soundOf(k),
        rating: mood(rating) || undefined,
        head: [file ? { text: "▶ file", title: "A video from the media bin" } : no ? { text: `Scene ${no}`, title: `Made by Scene ${no}. It is a video of its own now: cut and move it as you like` } : { text: "▶ video", title: "The scene that made it was removed" },
          `${k.dur_sec.toFixed(1)}s`, ...(RATED[mood(rating)] ? [RATED[mood(rating)]] : []), ...tags(k)],
        thumbs: k.media && isPicture(k.media.filename) ? [stillOf(k.media, k.promptId)] : file && !gone ? [thumbOf(file)] : undefined,       // a picture render shows as that picture
        title: (gone ? "(file deleted from the bin)" : file && names.get(file)) || first(take && (take.render.text ?? (take.scene || {}).text)) || "Video",
        selected: picked.includes(k.id), focus: k.id === focus, excluded: Boolean(k.excluded),
        actions: actions(k),
      };
    }),
  };
}

const SIGNS = [["first_frame", "◧", "First frame: the video starts with this picture"], ["last_frame", "◨", "Last frame: the video ends on this picture"], ["source_image", "◐", "Aspect ratio source: a picture sets this scene's shape"]];
/** What a new video does to the ones there: always written on the timeline. */
export const RULE = "A new video starts where its scene starts and replaces what it covers on Video 1, also another scene's video. Nothing else moves.";

/** The plan: where each scene's video will land when Generate makes them all, and how long it will be. It can only be picked. */
export function sceneLane(p, picked, focus, actions = () => []) {
  return {
    id: "scenes", label: "Scenes", kind: "scene", note: RULE,
    clips: plan(p).map(({ scene: sc, start, dur }, i) => ({
      id: sc.id, start, dur,
      head: [{ text: `${i + 1}`, title: `Scene ${i + 1}` }, (p.scene_renders || {})[sc.id] ? { text: "✓", title: "Generated" } : { text: "◌", title: "Not generated yet" }, { text: `≈${dur.toFixed(1)}s`, title: "About how long its video will be" },
        ...SIGNS.filter(([key]) => sc[key]).map(([, text, title]) => ({ text, title })),
        ...((sc.guide_frames || []).length ? [{ text: `▣${sc.guide_frames.length}`, title: `Guide frames: the video passes through ${sc.guide_frames.length} picture${sc.guide_frames.length === 1 ? "" : "s"}` }] : [])],
      thumbs: sc.first_frame || sc.source_image ? [thumbOf(sc.first_frame || sc.source_image)] : undefined,       // the picture it starts from, or the one that gives its shape
      title: first(sc.text) || "(empty scene)",
      selected: picked.includes(sc.id), focus: sc.id === focus, excluded: Boolean(sc.excluded),
      actions: actions(sc),
    })),
  };
}
