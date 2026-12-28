// What a project's scenes are, as numbers: how long each will run and where its video will land. A scene is only the plan; what plays is on
// Video 1 (clips.js). Pure -- every function takes the project it reads, so the same answers come out on the timeline and in a run.

/** A pipeline role that `drives` the plan's length or rate is fed from the project number the timeline draws. */
export const DRIVEN = { frames: "num_frames_per_scene", fps: "frame_rate" };

/** A render that is a picture file, not a clip. */
export const isPicture = (name) => /\.(png|jpe?g|webp)$/i.test(name || "");

/** How many pictures one clip can pass through (as client/stations.py has them). */
export const MAX_GUIDES = 8;
/** Frame counts a model can make: `base + k * step`. LTX is 8k+1; a family says its own (see the probe). */
export const LTX_GRID = { step: 8, base: 1, fps: null };

export function snapFrames(n, mode = "round", grid = LTX_GRID) {
  const k = (Math.round(Number(n) || 0) - grid.base) / grid.step;
  const k2 = mode === "floor" ? Math.floor(k) : mode === "ceil" ? Math.ceil(k) : Math.round(k);
  return Math.max(grid.step + grid.base, k2 * grid.step + grid.base);
}

/** The text put in front of a scene's prompt: its own prefix when it has one (even an empty one), else the project's anchor. */
export const anchorOf = (sc, p) => (sc && typeof sc.anchor === "string" ? sc.anchor : (p && p.anchor) || "");

// "project" follows the project; a scene with a length of its own (custom) owns its number.
export function effFrames(sc, p) {
  if (!sc || (sc.frames_mode || "project") === "project") return p.num_frames_per_scene || 97;
  return sc.frames != null ? sc.frames : p.num_frames_per_scene || 97;
}
export function effFps(sc, p) {
  if (!sc || (sc.fps_mode || "project") === "project") return p.frame_rate || 25;
  return sc.fps != null ? sc.fps : p.frame_rate || 25;
}

/** How long the scene's next video will be, as near as it can be told: a model may play its frames at a rate of its own, so a video it already
 *  made here (this scene's, else any other's) says the rate better than the project does. */
export function planSeconds(sc, p) {
  const frames = effFrames(sc, p), fps = effFps(sc, p) || 25, renders = p.scene_renders || {};
  const tells = (r) => r && r.durationSec > 0 && r.frames > 0 && (r.fps ?? fps) === fps;
  const made = [renders[sc.id], ...Object.values(renders)].find(tells);
  return made ? (frames * made.durationSec) / made.frames : frames / fps;
}

/** The Scenes row: every scene one after another -> [{ id, scene, start, dur }]. A left-out one keeps its place, so the others' videos do not
 *  land on the video it has. */
export function plan(p) {
  let at = 0;
  return (p.scenes || []).map((scene) => { const out = { id: scene.id, scene, start: at, dur: planSeconds(scene, p) }; at += out.dur; return out; });
}

/** Where a scene's next video starts on the timeline, in seconds. */
export const startOf = (p, id) => (plan(p).find((s) => s.id === id) || { start: 0 }).start;

/** How long all scenes together will be. */
export const planTotal = (p) => { const last = plan(p).at(-1); return last ? last.start + last.dur : 0; };

/** The number a scene goes by everywhere in the app: its place in the plan, from 1. 0 when it is not in the project. */
export const sceneNo = (p, id) => (p.scenes || []).findIndex((s) => s.id === id) + 1;

/** Seconds to `HH:MM:SS` (or `MM:SS` under an hour). */
export function clock(sec) {
  const whole = Math.max(0, Math.floor(sec));
  const h = Math.floor(whole / 3600), m = Math.floor(whole / 60) % 60, s = whole % 60;
  const two = (n) => String(n).padStart(2, "0");
  return h ? `${two(h)}:${two(m)}:${two(s)}` : `${two(m)}:${two(s)}`;
}

/** Scene 1: what an action on a scene works on while nothing is picked on the timeline. */
export const firstScene = (project) => (project.scenes || [])[0] || null;
