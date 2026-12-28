// What is selected on the timeline: scenes of the Scenes row or videos of Video 1, never both. Each is a set with one in focus and an anchor for
// shift-ranges. Nothing is selected until the user picks. Click picks one, cmd/ctrl toggles, shift extends from the anchor. Pure; the project says
// which scene is focused. Picking a video puts the scene that made it in focus, so its prompt, takes and Generate are at hand.
import { clipById } from "./clips.js";
import { firstScene } from "./scenes.js";

const laneShown = (lane) => Boolean(lane && (lane.audio || lane.overlay));
/** The video picked on Video 1 (the one in focus), or null: not while a sound or an overlay is picked there. */
export const shownVideo = ({ project, selection, timelineSelection: lane }) => (!project.project || laneShown(lane) ? null : clipById(project.project, selection.clip));

/** The scene the timeline shows as picked and in focus: a picked scene, or the one that made the picked video. null when there is none. */
export function shownScene(app) {
  const { project, selection, timelineSelection: lane } = app;
  if (!project.project || laneShown(lane)) return null;
  const video = shownVideo(app), id = video ? video.scene_id : selection.ids.includes(selection.focus) ? selection.focus : null;
  return (id && project.project.scenes.find((s) => s.id === id)) || null;
}

/** Every picked scene, and the scenes that made the picked videos, in the plan's order. */
export function pickedScenes({ project, selection }) {
  const open = project.project, ids = new Set([...selection.ids, ...((selection.clips || []).map((id) => (clipById(open, id) || {}).scene_id))]);
  return open ? open.scenes.filter((s) => ids.has(s.id)) : [];
}

/** The scene an action works on: the one shown, else Scene 1 while nothing at all is picked. */
export const workScene = (app) => shownScene(app) || (app.project.project && !shownVideo(app) ? firstScene(app.project.project) : null);

/** One row's own picks: `have()` its ids now, `focus()`/`onFocus(id)` which one is in front. */
function picks(have) {
  let ids = [], anchor = null;
  const heal = () => { const all = new Set(have()); ids = ids.filter((id) => all.has(id)); if (anchor && !all.has(anchor)) anchor = null; };
  return {
    get ids() { heal(); return [...ids]; },
    clear() { ids = []; anchor = null; },
    /** -> the id now in focus. */
    pick(id, { additive = false, range = false } = {}, order = have()) {
      heal();
      if (range && anchor) {
        const a = order.indexOf(anchor), b = order.indexOf(id);
        ids = a < 0 || b < 0 ? [id] : order.slice(Math.min(a, b), Math.max(a, b) + 1);
      } else if (additive) {
        ids = ids.includes(id) ? ids.filter((x) => x !== id) : [...ids, id];
        anchor = ids.includes(id) ? id : ids[ids.length - 1] || null;     // after un-picking, the last one still picked
      } else { ids = [id]; anchor = id; }
      return ids.includes(id) ? id : ids[ids.length - 1] || null;
    },
  };
}

export function createSelection({ project }) {
  const videos = () => (project.project && project.project.video_clips) || [];
  const scenes = picks(() => project.scenes.map((s) => s.id)), clips = picks(() => videos().map((k) => k.id));
  let projectId = project.project?.id, front = null;           // `front`: the video in focus
  const heard = new Set();
  const say = () => heard.forEach((fn) => { try { fn(); } catch { /* one listener must not stop the rest */ } });
  const heal = () => { const now = project.project?.id; if (projectId !== now) { projectId = now; scenes.clear(); clips.clear(); front = null; } };

  return {
    /** The picked scenes. */
    get ids() { heal(); return scenes.ids; },
    has(id) { return this.ids.includes(id); },
    get focus() { return project.selectedId; },
    /** The picked videos, and the one in focus. */
    get clips() { heal(); return clips.ids; },
    get clip() { const ids = this.clips; return ids.includes(front) ? front : ids[ids.length - 1] || null; },
    on: (fn) => { heard.add(fn); return () => heard.delete(fn); },
    /** `order`: ids as the timeline shows them, which is what a range means. */
    pick(id, how, order) {
      heal();
      if (!project.scenes.some((s) => s.id === id)) return;
      clips.clear();
      const focus = scenes.pick(id, how, order);
      if (focus) project.select(focus);
      say();
    },
    pickClip(id, how, order) {
      heal();
      if (!clipById(project.project, id)) return;
      scenes.clear();
      front = clips.pick(id, how, order);
      const from = front && clipById(project.project, front).scene_id;
      if (from) project.select(from);
      say();
    },
    clear() { heal(); scenes.clear(); clips.clear(); say(); },
    /** The project was replaced or restructured: drop what no longer exists. */
    heal() { heal(); say(); },
  };
}
