// The project as lanes of clips: what the timeline stage draws. Pure.
import { segments, isVideoClip, isPicture, effFps } from "../../shell/scenes.js";

/** A small still of a picture render, from the render module's poster route. */
const stillOf = (m, run) => `/fun/api/m/render/poster?filename=${encodeURIComponent(m.filename)}&subfolder=${encodeURIComponent(m.subfolder || "")}&type=${encodeURIComponent(m.type || "output")}${run ? `&v=${encodeURIComponent(run)}` : ""}`;       // `run`: the run that made the file, so a reused file name is not answered from the browser's cache

const first = (t) => { const line = (t || "").split("\n")[0] || ""; return line.length > 200 ? `${line.slice(0, 200)}…` : line; };

const LIKED = new Set(["Perfect", "Nailed it", "Missing action", "Missing details", "Wrong details"]);
const DISLIKED = new Set(["Missing quality", "Missing action + quality", "Missing details + quality", "Wrong action", "Wrong action + quality", "Awful"]);

/** "liked" / "disliked" / "" from a saved rating word (numbers: 6+ is liked; "-Just forget it-" is none). */
export function mood(rating) {
  const v = String(rating || "").replace(/\|loved$/, "").trim();
  if (!v || v.startsWith("-")) return "";
  if (/^\d+$/.test(v)) return Number(v) >= 6 ? "liked" : "disliked";
  return LIKED.has(v) ? "liked" : DISLIKED.has(v) || v.toLowerCase().startsWith("disliked") ? "disliked" : "";       // v4's category words, by the sign of their reward
}

export function videoLane(p, picked, focus, actions = () => [], ghostActions = () => [], tags = () => []) {
  const renders = p.scene_renders || {};
  return {
    id: "video", label: "Video", kind: "video", reorder: true, nudge: true, slip: true,
    clips: segments(p).map((seg) => {
      if (seg.kind === "gap") return { id: seg.id, start: seg.start, dur: seg.dur, title: "pause", ghost: true };
      if (seg.kind === "ghost") return { id: seg.id, start: seg.start, dur: seg.dur, title: first(seg.ghost.text) || "removed", ghost: true, actions: ghostActions(seg.ghost) };
      const sc = seg.scene;
      const rendered = Boolean(renders[sc.id]);
      return {
        id: sc.id, start: seg.start, dur: seg.dur, trim: true,
        rating: mood(sc.rating) || undefined,
        head: [isVideoClip(sc) ? "▶ video" : rendered ? "✓" : "◌", ...(sc.source_image ? ["◐"] : []), `${seg.dur.toFixed(1)}s`, ...(mood(sc.rating) ? [mood(sc.rating) === "liked" ? "★" : "✕"] : []), ...tags(sc)],
        thumbs: renders[sc.id] && renders[sc.id].media && isPicture(renders[sc.id].media.filename) ? [stillOf(renders[sc.id].media, renders[sc.id].promptId)]       // a picture render shows as that picture
          : sc.source_image ? [`/fun/api/media/${encodeURIComponent(sc.source_image)}/thumb`] : undefined,       // else the picture it starts from
        title: first(sc.text) || "(empty scene)",
        selected: picked.includes(sc.id), focus: sc.id === focus, excluded: Boolean(sc.excluded),
        actions: actions(sc),
      };
    }),
  };
}

/** Frames at `sec` into scene `sc`, for Split. */
export const framesAt = (sc, p, sec) => Math.round(sec * effFps(sc, p));

/** The sound that came with the picture, one block under each clip. */
export const audioLane = (p, picked, selectedAudio = null) => ({
  id: "audio", label: "Original", kind: "audio",
  clips: segments(p).filter((s) => s.kind === "scene").map((s, i) => ({ id: `a:${s.id}`, start: s.start, dur: s.dur, title: `S${i + 1}`, selected: selectedAudio === `a:${s.id}`, excluded: Boolean(s.scene.excluded) })),
});
