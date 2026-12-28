// What a project's scenes are, as numbers: how long each runs, in what order the cut plays them, and where
// each begins on the timeline. Pure -- every function takes the project (and renders) it reads, so the same
// answers come out on the timeline, in the player and in a run.

/** A pipeline role that `drives` the plan's length or rate is fed from the project number the timeline draws. */
export const DRIVEN = { frames: "num_frames_per_scene", fps: "frame_rate" };

/** A render that is a picture file, not a clip. */
export const isPicture = (name) => /\.(png|jpe?g|webp)$/i.test(name || "");

export const genUnitId = (sc) => (sc && (sc.gen_unit_id || sc.id)) || "";
export const isVideoClip = (sc) => Boolean(sc && sc.source && sc.source.type === "video");
export const isGenerative = (sc) => Boolean(sc) && !isVideoClip(sc) && !sc.reused;       // a reused copy (from older projects) only replays media that already exists
/** A timeline cut of one generated clip: only its root owns the prompt, rating and source. */
export const isSubclip = (sc) => Boolean(sc) && (sc.cut_offset_frames || 0) > 0;

/** The unit's root scene (the one that owns text/source), or the first of the unit. */
export function unitRoot(p, unit) {
  const group = (p.scenes || []).filter((s) => genUnitId(s) === unit);
  return group.find((s) => !isSubclip(s)) || group[0] || null;
}

/** The unit a run was started for by the id of its scene, also when that half of a split scene is gone; "" when the whole unit is. */
export function unitOf(p, sceneId) {
  const sc = (p.scenes || []).find((s) => s.id === sceneId) || (p.scenes || []).find((s) => genUnitId(s) === sceneId);
  return genUnitId(sc);
}

/** What the model is given for a unit is held by its root: a cut shows and changes the root's, since the whole uncut scene is made at once. */
export const UNIT_FIELDS = ["text", "anchor", "source_image", "first_frame", "last_frame", "guide_frames", "references"];
/** How many pictures one clip can pass through (as client/stations.py has them). */
export const MAX_GUIDES = 8;
export const ownerOf = (p, sc) => (isSubclip(sc) && unitRoot(p, genUnitId(sc))) || sc;
/** Frame counts a model can make: `base + k * step`. LTX is 8k+1; a family says its own (see the probe). */
export const LTX_GRID = { step: 8, base: 1, fps: null };

export function snapFrames(n, mode = "round", grid = LTX_GRID) {
  const k = (Math.round(Number(n) || 0) - grid.base) / grid.step;
  const k2 = mode === "floor" ? Math.floor(k) : mode === "ceil" ? Math.ceil(k) : Math.round(k);
  return Math.max(grid.step + grid.base, k2 * grid.step + grid.base);
}

// "project" follows the project; a trimmed scene (timeline/custom) owns its number.
/** The text put in front of a scene's prompt: its own prefix when it has one (even an empty one), else the project's anchor. */
export const anchorOf = (sc, p) => (sc && typeof sc.anchor === "string" ? sc.anchor : (p && p.anchor) || "");

export function effFrames(sc, p) {
  if (!sc || (sc.frames_mode || "project") === "project") return p.num_frames_per_scene || 97;
  return sc.frames != null ? sc.frames : p.num_frames_per_scene || 97;
}
export function effFps(sc, p) {
  if (!sc || (sc.fps_mode || "project") === "project") return p.frame_rate || 25;
  return sc.fps != null ? sc.fps : p.frame_rate || 25;
}

/** What the next Generate would make: ignores any render already there. */
export function planSeconds(sc, p) {
  if (isVideoClip(sc) && sc.source_dur != null) return sc.source_dur;
  return effFrames(sc, p) / (effFps(sc, p) || 25);
}

/** How long the clip plays. A render is IMMUTABLE: it keeps the length it was made at, so changing the project
 *  can never cut off its tail -- unless the scene has an explicit length of its own (trim/slip/split). */
export function seconds(sc, p, renders = p.scene_renders || {}) {
  const made = renders[sc.id] && renders[sc.id].durationSec;
  if (made != null && !isVideoClip(sc) && sc.source_dur == null && (sc.frames_mode || "project") === "project") return made;
  return planSeconds(sc, p);
}

/** The cut: scenes in timeline order. Until a person pins an order by hand it simply follows the plan. */
export function orderedScenes(p) {
  const scenes = p.scenes || [];
  if (!p.timeline_manually_ordered) return scenes;
  const byId = new Map(scenes.map((s) => [s.id, s]));
  const seen = new Set();
  const out = [];
  for (const id of p.timeline_order || []) { const s = byId.get(id); if (s && !seen.has(id)) { out.push(s); seen.add(id); } }
  for (const s of scenes) if (!seen.has(s.id)) out.push(s);
  return out;
}

/** The number a scene goes by everywhere in the app: its place on the timeline, from 1. 0 when it is not in the project. */
export const sceneNo = (p, id) => orderedScenes(p).findIndex((s) => s.id === id) + 1;

/** What the timeline plays, in order, with where each part starts: scenes and the pauses between. -> [{ kind, id, scene?, start, dur }] */
export function segments(p) {
  const flat = [];
  for (const sc of orderedScenes(p)) {
    flat.push({ kind: "scene", id: sc.id, scene: sc, dur: seconds(sc, p) });
    const gap = Math.max(0, +sc.gap_after_sec || 0);
    if (gap > 0.001) flat.push({ kind: "gap", id: `gap:${sc.id}`, dur: gap });
  }
  let at = 0;
  return flat.map((seg) => { const out = { ...seg, start: at }; at += seg.dur; return out; });
}

export const totalSeconds = (p) => {
  const last = segments(p).at(-1);
  return (p.audio_tracks || []).reduce((end, track) => track.kind === "detached"
    ? Math.max(end, (track.start_sec || 0) + (track.source_dur || 0)) : end, last ? last.start + last.dur : 0);
};

/** Seconds to `HH:MM:SS` (or `MM:SS` under an hour). */
export function clock(sec) {
  const whole = Math.max(0, Math.floor(sec));
  const h = Math.floor(whole / 3600), m = Math.floor(whole / 60) % 60, s = whole % 60;
  const two = (n) => String(n).padStart(2, "0");
  return h ? `${two(h)}:${two(m)}:${two(s)}` : `${two(m)}:${two(s)}`;
}

/** Scene 1: what an action on a clip works on while nothing is picked on the timeline. */
export const firstScene = (project) => orderedScenes(project).find(isGenerative) || null;
