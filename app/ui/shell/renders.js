// What the steps that rewrite a finished render (upscale, interpolate) share: naming a file, waiting for its background job, swapping it under every
// scene that plays it, and remembering which steps a file has been through so two "always" modes can never feed each other forever. Pure of the page.

export const keyOf = (m) => `${m.type || "output"}/${m.subfolder || ""}/${m.filename}`;

/** For the "always" modes: a function to call at every change of the open project, that answers the media rendered since the last call. What was there
 *  when a project was first opened is left alone, and so is a file that is already the scene's or among its takes: stepping to another take
 *  makes no video. A render that arrived while another project was open is answered when its project is opened again. */
export function freshRenders() {
  const left = new Map();                                      // project id -> the files it had when it was left
  let seen = null, obj = null, id = "";
  const files = (pr) => new Set([...Object.values(pr.scene_renders || {}), ...Object.values(pr.scene_variants || {}).flat()].filter((r) => r && r.media).map((r) => keyOf(r.media)));
  return (open) => {
    if (seen && (!open || open.id !== id)) { left.set(id, seen); seen = null; }
    if (!open) { obj = null; id = ""; return []; }
    const now = files(open), before = open === obj ? seen : open.id !== id ? left.get(open.id) : null;       // undo and redo put an older copy of the same project back: not a new render
    obj = open; id = open.id; seen = now;
    return before ? [...new Map(Object.values(open.scene_renders || {}).filter((r) => r && r.media && !before.has(keyOf(r.media))).map((r) => [keyOf(r.media), r.media])).values()] : [];
  };
}

const active = new Map();                                      // id -> its stop call, for the Upscale / Interpolate jobs this page is waiting for
const asked = new Set();                                       // ids Stop was pressed for: whatever ends them afterwards is a stop
const listeners = [];
const changed = () => { for (const fn of listeners) { try { fn(); } catch { /* one listener must not stop the others */ } } };
/** How many jobs the Stop button can stop right now. */
export const jobsRunning = () => active.size;
/** -> a function that stops listening. */
export const onJobs = (fn) => { listeners.push(fn); return () => { const i = listeners.indexOf(fn); if (i >= 0) listeners.splice(i, 1); }; };
/** The Stop button: ask every job this page is waiting for to stop, each through its own module's route. */
export const stopJobs = () => Promise.all([...active].map(async ([id, stop]) => {
  try { const r = await stop(id); if (r && r.stopped) asked.add(id); } catch { /* the request failed: the job runs on, and a real failure later is still a failure */ }
}));
/** What waitJob throws for a job that was stopped: not a failure, so callers say "stopped" and not "failed". */
export class JobStopped extends Error { constructor() { super("Stopped."); this.stopped = true; } }

/** Wait for a FunUI background job. `read(id)` -> {state: running | done | error | stopped, media, detail}. -> the media, or throws a sentence (a JobStopped when it was stopped). `sleep` is injectable so a test need not wait.
 *  `told(id)`: called once the end is known here, so a page opened later does not look after this job again. */
export async function waitJob(read, id, sleep = (ms) => new Promise((r) => setTimeout(r, ms)), stop = () => {}, told = async () => {}) {
  let lost = 0;
  active.set(id, stop); changed();
  try {
    for (;;) {
      await sleep(1000);
      let r;
      try { r = await read(id); } catch (err) {
        if (err.status === 404) throw new Error("The backend restarted while it was working");
        if (++lost < 30) continue;                                    // a dropped reply is not a failed job
        throw new Error("lost contact with the backend");
      }
      lost = 0;
      if (["done", "error", "stopped"].includes(r.state)) Promise.resolve().then(() => told(id)).catch(() => {});
      if (r.state === "stopped" || (r.state === "error" && asked.has(id))) throw new JobStopped();       // a chunk that failed while Stop was landing is still a stop
      if (r.state === "error") throw new Error(r.detail || "failed inside the backend");
      if (r.state === "done") return r.media;
    }
  } finally { active.delete(id); asked.delete(id); changed(); }
}

/** The same video twice: the backend answers a request it has already made with the file it has. */
export const sameTake = (a, b) => Boolean(a && b && a.media && b.media) && keyOf(a.media) === keyOf(b.media) && (a.promptId || "") === (b.promptId || "");

/** Where the render `now` sits among `takes` (-1: it is not one of them). One run can have several files: as it came, upscaled, interpolated. */
export function takeAt(takes, now) {
  if (!now) return -1;
  const file = (t) => Boolean(t.media && now.media) && keyOf(t.media) === keyOf(now.media), run = (t) => !now.promptId || t.promptId === now.promptId;
  const exact = takes.findIndex((t) => file(t) && run(t));
  return exact >= 0 || !now.promptId ? exact : takes.findIndex(run);
}

/** Whether a scene has `media` as its take now, or a video on the timeline plays it (a finished job's file may have gone to another take). */
export const plays = (p, media) => [...Object.values((p || {}).scene_renders || {}), ...((p || {}).video_clips || [])].some((r) => r && r.media && keyOf(r.media) === keyOf(media));

/** Every scene render and every video on the timeline that plays `from` gets `to` (one file backs a whole chain run); `from` stays as a take of its own beside it. -> how many were swapped. */
export function swap(p, from, to) {
  const same = (m) => !!m && keyOf(m) === keyOf(from);
  let n = 0;
  const onClip = new Set();
  for (const s of p.scenes || []) {                              // a render from before takes were kept: the original becomes the first one
    const r = (p.scene_renders || {})[s.id];
    if (r && same(r.media) && !((p.scene_variants || {})[s.id] || []).length)
      (p.scene_variants ||= {})[s.id] = [{ media: r.media, ...(r.promptId ? { promptId: r.promptId } : {}), rating: s.rating || "", rated: s.rated || {}, ...(r.durationSec ? { secs: r.durationSec } : {}), ...(r.frames ? { frames: r.frames } : {}), ...(Number.isInteger(r.seed) ? { seed: r.seed } : {}), ...(r.text !== undefined ? { text: r.text } : {}), ...(r.expandedText !== undefined ? { expandedText: r.expandedText } : {}) }];
  }
  for (const [id, r] of Object.entries(p.scene_renders || {})) if (r && same(r.media)) { onClip.add(id); p.scene_renders[id] = { ...r, media: to }; n += 1; }
  for (const k of p.video_clips || []) if (same(k.media)) { k.media = to; n += 1; }
  for (const [id, list] of Object.entries(p.scene_variants || {})) {
    const i = (list || []).findIndex((t) => same(t.media));
    if (i < 0) continue;
    const sc = onClip.has(id) && (p.scenes || []).find((s) => s.id === id);
    if (sc) Object.assign(list[i], { rating: sc.rating || "", rated: sc.rated || {} });       // it leaves the clip: its rating is kept with it
    list.splice(i + 1, 0, { ...structuredClone(list[i]), media: to });
    n += 1;
  }
  return n;
}

/** Where each step writes its files (modules/output/render/upscale.py and modules/output/interpolate/nodes.py say the same). */
export const FOLDERS = { upscale: "funui_upscaled", interpolate: "funui_interpolated" };
const steps = new Map();                                       // file key -> the steps it has been through
const doneOf = (m) => new Set([...(steps.get(keyOf(m)) || []), ...(Array.isArray(m.steps) ? m.steps : []), ...Object.keys(FOLDERS).filter((k) => FOLDERS[k] === m.subfolder)]);
/** Whether `media` already went through `step`. */
export const wentThrough = (media, step) => doneOf(media).has(step);
/** `to` came out of `from` by `step`: it has been through all of `from`'s steps and this one. Written on `to` too, which is saved with the project. */
export const derived = (from, to, step) => { const all = doneOf(from).add(step); steps.set(keyOf(to), all); to.steps = [...all]; };
/** Whether `media` is as the model made it. */
export const untouched = (media) => !doneOf(media).size;
const inWork = new Set();                                      // files a step (Upscale or Interpolate) is working on: both replace the same render
/** Take `media` for a step: false when another one has it. `free` gives it back. */
export const take = (media) => { const k = keyOf(media); if (inWork.has(k)) return false; inWork.add(k); return true; };
export const free = (media) => { inWork.delete(keyOf(media)); };
const gaveUpWatchers = [];
/** A step that was due on `media` (an "always" mode) could not run: whoever waited for it may go on without it. */
export const gaveUp = (media, step) => { for (const fn of gaveUpWatchers) fn(media, step); };
export const onGaveUp = (fn) => { gaveUpWatchers.push(fn); };
/** Once, when the first project is open: `each({job_id, media, project_id})` for every job of `tool` whose page was closed or loaded again meanwhile.
 *  -> what to call at every change of the page. */
export function pickUpJobs(api, project, tool, each) {
  let asked = !api.toolJobsLeft;
  return () => {
    if (asked || !project.project) return;
    asked = true;
    Promise.resolve(api.toolJobsLeft(tool)).then((jobs) => jobs.forEach(each)).catch(() => {});
  };
}

/** Every render file a project names (every scene's, every take, and the videos on the timeline), once each. */
export function renderFiles(p) {
  const seen = new Map();
  const add = (m) => { if (m && m.filename && !seen.has(keyOf(m))) seen.set(keyOf(m), { filename: m.filename, subfolder: m.subfolder || "", type: m.type || "output" }); };
  Object.values(p.scene_renders || {}).forEach((r) => add(r && r.media));
  (p.video_clips || []).forEach((k) => add(k.media));
  Object.values(p.scene_variants || {}).forEach((list) => (list || []).forEach((t) => add(t && t.media)));
  return [...seen.values()];
}

const MAX_PAST_RATINGS = 5000;

/** Forget every render, take and video on the timeline whose file is gone (`gone`: a Set of keyOf names). A scene left without a render is "not made yet" again.
 *  A rating is about the prompt it was given to, not about the file: each one moves to the project's `past_ratings`
 *  ({rating, rated: {text, at}, promptId}), where what learns from ratings still reads it. -> true when something was forgotten. */
export function forgetGone(p, gone) {
  let hit = false;
  const dead = (m) => Boolean(m && m.filename && gone.has(keyOf(m)));
  const keep = (rating, rated, text, promptId) => {
    if (!rating || String(rating).startsWith("-")) return;          // "Just forget it" is no rating
    const about = { ...(rated || {}) };
    if (typeof about.text !== "string") about.text = text || "";
    (p.past_ratings ||= []).push({ rating, rated: about, ...(promptId ? { promptId } : {}) });
  };
  const onClip = new Map();                 // scene id -> the render that was on it: its take holds the same rating, kept once
  for (const [id, r] of Object.entries(p.scene_renders || {})) {
    if (!dead(r && r.media)) continue;
    const sc = (p.scenes || []).find((s) => s.id === id);
    onClip.set(id, r);
    if (sc) keep(sc.rating, sc.rated, r.text ?? sc.text, r.promptId);
    if (sc) Object.assign(sc, { rating: "", rated: {} });
    delete p.scene_renders[id];
    hit = true;
  }
  for (const [id, list] of Object.entries(p.scene_variants || {})) {
    const was = onClip.get(id);
    const same = (t) => was && (was.promptId ? t.promptId === was.promptId : (t.media || {}).filename === (was.media || {}).filename);
    const left = [];
    for (const t of list || []) {
      if (!dead(t && t.media)) { left.push(t); continue; }
      if (!same(t)) keep(t.rating, t.rated, t.text, t.promptId);
    }
    if (left.length === (list || []).length) continue;
    if (left.length) p.scene_variants[id] = left; else delete p.scene_variants[id];
    hit = true;
  }
  const playing = (p.video_clips || []).filter((k) => !dead(k.media));
  if (playing.length < (p.video_clips || []).length) { p.video_clips = playing; hit = true; }
  if (p.past_ratings && p.past_ratings.length > MAX_PAST_RATINGS) p.past_ratings.splice(0, p.past_ratings.length - MAX_PAST_RATINGS);
  return hit;
}

/** The finished videos of what is picked: what an upscale or interpolate button works on. A picked video is itself, a picked scene its take. */
export function pickedRenders(project, sel) {
  if (!project) return [];
  const found = new Map(), add = (m) => { if (m && m.filename) found.set(keyOf(m), m); };
  (sel.clips || []).forEach((id) => add(((project.video_clips || []).find((k) => k.id === id) || {}).media));
  if ((sel.clips || []).length) return [...found.values()];
  for (const id of (sel.ids || []).length ? sel.ids : [((project.scenes || [])[0] || {}).id]) add(((project.scene_renders || {})[id] || {}).media);
  return [...found.values()];
}
