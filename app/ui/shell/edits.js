// Changes to a project's scenes, as plain functions on the open project: `project.edit((p) => addScene(p))`.
// Each mutates in place and answers truthy when it changed something. They know what a scene IS (gen units,
// the cut order) and nothing about the screen.
import { trackFor } from "./audio.js";
import { segments } from "./scenes.js";
import {
  MAX_GUIDES, UNIT_FIELDS, genUnitId, isVideoClip, isSubclip, effFps, seconds, snapFrames, LTX_GRID,
} from "./scenes.js";

const clone = (x) => JSON.parse(JSON.stringify(x));
const newId = () => "c" + Math.random().toString(36).slice(2, 10) + Date.now().toString(36);
const index = (p, id) => (p.scenes || []).findIndex((s) => s.id === id);

/** What "all scenes" means for each picture a scene has one of: the project field that keeps it for the scenes still to come. */
export const FOR_ALL = { source_image: "fixed_source_image", first_frame: "fixed_first_frame", last_frame: "fixed_last_frame" };

/** The pictures and references every new scene starts with. */
export function startsWith(p) {
  const out = {};
  for (const [key, fixed] of Object.entries(FOR_ALL)) if (p[fixed]) out[key] = p[fixed];
  if ((p.every_references || []).length) out.references = [...p.every_references];
  return out;
}

/** Give every scene, and each one added later, this picture as its `key`; when they have it already, take it off again: each scene gets back what
 *  it had before (kept in `p.before_all`, by scene). -> { on, n, back }: scenes changed, and how many got a picture of their own back. */
export function useForAll(p, key, id) {
  const shared = p[FOR_ALL[key]], on = shared !== id, before = { ...((p.before_all || {})[key] || {}) }, out = { on, n: 0, back: 0 };
  p[FOR_ALL[key]] = on ? id : null;
  for (const s of p.scenes || []) {
    if (on) {
      if (!(s.id in before) || (shared && s[key] !== shared)) before[s.id] = s[key] && s[key] !== shared ? s[key] : null;       // what every scene had until now is not its own
      if (s[key] === id) continue;
      s[key] = id;
    } else {
      if (s[key] !== id || before[s.id] === id) continue;          // picked for this scene alone
      s[key] = before[s.id] || (key === "source_image" ? "" : null);
      if (before[s.id]) out.back += 1;
    }
    out.n += 1;
  }
  p.before_all = { ...(p.before_all || {}), [key]: on ? before : {} };
  return out;
}

/** The same for a reference. `room(scene)` says whether the scene can take one more, `has(scene)` whether it has it already (a pinned one counts).
 *  -> { on, n, have, full } */
export function referenceForAll(p, id, { has, room }) {
  const every = p.every_references || [], on = !every.includes(id), out = { on, n: 0, have: 0, full: 0 };
  p.every_references = on ? [...every, id] : every.filter((x) => x !== id);
  const own = { ...((p.before_all || {}).references || {}) }, had = own[id] || [];          // the scenes that had it by themselves keep it
  if (on) own[id] = (p.scenes || []).filter((s) => (s.references || []).includes(id)).map((s) => s.id); else delete own[id];
  p.before_all = { ...(p.before_all || {}), references: own };
  for (const s of p.scenes || []) {
    if (!on) { if ((s.references || []).includes(id) && !had.includes(s.id)) { s.references = s.references.filter((x) => x !== id); out.n += 1; } continue; }
    if (has(s)) out.have += 1;
    else if (!room(s)) out.full += 1;
    else { s.references = [...(s.references || []), id]; out.n += 1; }
  }
  return out;
}

/** `guides` with the pictures `ids` added, spread evenly over a clip of `length` seconds, in order of time. */
export function withGuides(guides, ids, length) {
  const fresh = ids.slice(0, Math.max(0, MAX_GUIDES - guides.length));
  return [...guides, ...fresh.map((media, i) => ({ media, at: Math.round(length * (i + 1) / (fresh.length + 1) * 10) / 10, strength: 1 }))].sort((a, b) => a.at - b.at);
}

/** A fresh, empty scene on the end of the plan. */
export function addScene(p, sourceType = "carry") {
  const sc = { id: newId(), text: "", source: { type: sourceType }, excluded: false, frames_mode: "project", fps_mode: "project", ...startsWith(p) };
  p.scenes.push(sc);
  return sc;
}

/** Every picture in any scene's own reference list. The pinned ones (project.fixed_references) are a separate setting and are not counted. */
export function allReferences(p) {
  return new Set((p.scenes || []).flatMap((s) => s.references || []));
}

/** Empty every scene's own reference list; the pins stay, and scenes added later start with none. -> how many pictures were in use (0: nothing changed). */
export function clearReferences(p) {
  const n = allReferences(p).size;
  for (const s of p.scenes || []) if ((s.references || []).length) s.references = [];
  if ((p.every_references || []).length) p.every_references = [];
  if (p.before_all) p.before_all = { ...p.before_all, references: {} };
  return n;
}

/** Let go of every picture, clip and sound the project gives the model that `gone(id)` says is no longer in the media bin. -> whether anything went. */
export function dropMedia(p, gone) {
  let hit = false;
  const lost = (id) => Boolean(id) && gone(id);
  for (const [key, fixed] of Object.entries(FOR_ALL)) {
    if (lost(p[fixed])) { p[fixed] = null; hit = true; }
    const before = (p.before_all || {})[key] || {};
    for (const id of Object.keys(before)) if (lost(before[id])) { before[id] = null; hit = true; }
  }
  if ((p.every_references || []).some(lost)) { p.every_references = p.every_references.filter((id) => !lost(id)); hit = true; }
  const fixed = Object.entries(p.fixed_references || {}), kept = fixed.filter(([id]) => !lost(id));
  if (kept.length < fixed.length) { p.fixed_references = Object.fromEntries(kept); hit = true; }
  for (const s of p.scenes || []) {
    if (lost(s.source_image)) { s.source_image = ""; hit = true; }
    for (const key of ["first_frame", "last_frame"]) if (lost(s[key])) { s[key] = null; hit = true; }
    if ((s.guide_frames || []).some((g) => lost(g.media))) { s.guide_frames = s.guide_frames.filter((g) => !lost(g.media)); hit = true; }
    if ((s.references || []).some(lost)) { s.references = s.references.filter((id) => !lost(id)); hit = true; }
  }
  return hit;
}

/** What on the timeline plays a file of the media bin that `gone(id)` says is not there -> { videos, sounds, pictures }, counted. Nothing is removed. */
export function missingMedia(p, gone) {
  const count = (ids) => new Set(ids.filter((id) => id && gone(id))).size;
  return { videos: count((p.scenes || []).map((s) => (s.source || {}).media_ref)),
    sounds: count((p.audio_tracks || []).flatMap((t) => [t.media_ref, t.pinned_bin_ref])),
    pictures: count((p.overlay_tracks || []).map((o) => o.media_ref)) };
}

/** Remove one scene. A root that owned a cut unit hands its prompt, pictures, source and offset to the next cut. */
export function removeScene(p, id) {
  const at = index(p, id);
  if (at < 0) return false;
  const sc = p.scenes[at];
  const unit = genUnitId(sc);
  const mates = p.scenes.filter((s) => genUnitId(s) === unit);
  if (!isSubclip(sc) && mates.length > 1) {
    const next = mates.find((s) => s.id !== id);
    next.cut_offset_frames = 0;
    for (const key of UNIT_FIELDS) { if (sc[key] === undefined) delete next[key]; else next[key] = clone(sc[key]); }
    if (sc.rating) { next.rating = sc.rating; next.rated = sc.rated || {}; }
    next.source = clone(sc.source || next.source || {});
    if (p.scene_variants && p.scene_variants[id]) { p.scene_variants[next.id] = p.scene_variants[id]; delete p.scene_variants[id]; }       // the takes follow the unit's new root
    for (const own of Object.values(p.before_all || {})) {                // so does what it had before a picture for all scenes
      if (id in own) { own[next.id] = own[id]; delete own[id]; }
      else for (const list of Object.values(own)) if (Array.isArray(list) && list.includes(id)) list.splice(list.indexOf(id), 1, next.id);
    }
    const removedFrames = sc.frames || 0;
    mates.filter((s) => s.id !== id && (s.cut_offset_frames || 0) > (sc.cut_offset_frames || 0))
      .forEach((s) => { s.cut_offset_frames = Math.max(0, s.cut_offset_frames - removedFrames); });
  }
  p.audio_tracks = (p.audio_tracks || []).filter((t) => !(t.kind === "separated" && t.scene_id === id));       // its sound goes with it: a lane with no clip could not be reached
  if (p.scene_renders) delete p.scene_renders[id];
  p.scenes = p.scenes.filter((s) => s.id !== id);
  if (p.timeline_order) p.timeline_order = p.timeline_order.filter((x) => x !== id);
  return true;
}

/** Back into the plan: a unit an earlier build took out of it but kept on the timeline. */
export function restoreToPlan(p, id) {
  const sc = p.scenes.find((s) => s.id === id);
  if (!sc) return false;
  p.scenes.filter((s) => genUnitId(s) === genUnitId(sc)).forEach((s) => { s.excluded = false; s.removed_from_plan = false; });
  return true;
}

/** Move a clip, or several together, within the CUT (never the plan) to `to`, an index among the other clips. Several keep their order. */
export function reorder(p, id, to, order) {
  const moved = order.filter((x) => [].concat(id).includes(x));
  if (!moved.length) return false;
  const ids = order.filter((x) => !moved.includes(x));
  const at = Math.max(0, Math.min(ids.length, to));
  ids.splice(at, 0, ...moved);
  if (ids.every((x, i) => x === order[i])) return false;
  p.timeline_order = ids;
  p.timeline_manually_ordered = true;     // from now on an edit to the plan must keep this order
  return true;
}

/** Start a clip at `startSec` on the timeline: the pause before it (kept on the clip's predecessor) grows or shrinks, and what follows
 *  moves along. A clip cannot start before the one in front of it ends, and the first clip stays at zero. */
export function nudge(p, id, startSec) {
  const segs = segments(p), at = segs.findIndex((s) => s.id === id && s.kind === "scene");
  if (at < 0) return false;
  let i = at - 1;
  while (i >= 0 && segs[i].kind === "gap") i--;                // the pause already in front of it
  const held = i >= 0 ? segs.slice(0, i + 1).reverse().find((s) => s.kind === "scene") : null;       // the pause lives on the last scene before it
  if (!held) return false;
  const before = segs[at - 1] && segs[at - 1].kind === "gap" ? segs[at - 1].dur : 0;
  const ends = segs[at].start - before;
  const gap = Math.round(Math.max(0, startSec - ends) * 100) / 100;
  const sc = p.scenes.find((x) => x.id === held.id);
  if (!sc || (Number(sc.gap_after_sec) || 0) === gap) return false;
  sc.gap_after_sec = gap;
  return true;
}

const modeToTimeline = (sc) => { if ((sc.frames_mode || "project") === "project") sc.frames_mode = "timeline"; };

/** Run for `sec` (from dragging an edge): whole grid steps, at least one step in the direction of the drag. */
export function resize(p, id, sec, grid = LTX_GRID) {
  const sc = p.scenes.find((s) => s.id === id);
  if (!sc || sc.frames_mode === "custom") return false;
  const fps = effFps(sc, p);
  const now = seconds(sc, p);
  const target = Math.max(0.1, sec);
  if (Math.abs(target - now) <= 0.02) return false;
  const cur = Math.max(1, Math.round(now * fps));
  if (isVideoClip(sc)) {
    sc.source_dur = target;
    sc.frames = snapFrames(target * fps, "round", grid);
  } else {
    const raw = target * fps;
    let frames = raw < cur - 0.01 ? snapFrames(raw, "floor", grid) : raw > cur + 0.01 ? snapFrames(raw, "ceil", grid) : cur;
    if (frames === cur) frames = raw < cur ? snapFrames(cur - grid.step, "floor", grid) : cur + grid.step;
    if (frames === cur) return false;
    sc.frames = frames;
  }
  modeToTimeline(sc);
  return true;
}

/** A separated clip's sound follows its picture's in-point (`shorten`: the head was cut off, so the sound loses its head too). */
function followLane(p, id, d, shorten) {
  const lane = trackFor(p, id);
  if (!lane) return;
  lane.pinned_in_sec = (lane.pinned_in_sec || 0) + d; lane.source_in_sec = lane.pinned_in_sec;
  if (shorten && lane.full_dur != null) lane.full_dur = Math.max(0.1, lane.full_dur - d);
  if (shorten && lane.pinned_dur != null) { lane.pinned_dur = Math.max(0.1, lane.pinned_dur - d); lane.source_dur = lane.pinned_dur; }
}

/** Cut `sec` off the start: the clip begins later in its source and runs shorter. */
export function trimLeft(p, id, sec, grid = LTX_GRID) {
  const sc = p.scenes.find((s) => s.id === id);
  if (!sc || sc.frames_mode === "custom") return false;
  const trim = Math.max(0.05, sec);
  if (isVideoClip(sc)) {
    const dur = sc.source_dur != null ? sc.source_dur : seconds(sc, p);
    if (trim >= dur - 0.05) return false;
    sc.source_in = (sc.source_in || 0) + trim;
    followLane(p, id, trim, true);
    sc.source_dur = Math.max(0.1, dur - trim);
    modeToTimeline(sc);
    return true;
  }
  const fps = effFps(sc, p);
  const cur = Math.max(1, Math.round(seconds(sc, p) * fps));
  const raw = cur - Math.max(1, Math.round(trim * fps));
  if (raw < grid.step + grid.base) return false;
  let next = snapFrames(raw, "floor", grid);
  if (next >= cur) next = Math.max(grid.step + grid.base, cur - grid.step);
  if (next >= cur) return false;
  sc.source_in = (sc.source_in || 0) + (cur - next) / fps;
  followLane(p, id, (cur - next) / fps, true);
  sc.frames = next;
  modeToTimeline(sc);
  return true;
}

/** Slide what plays within the clip without changing its length. */
export function slip(p, id, deltaSec) {
  const sc = p.scenes.find((s) => s.id === id);
  if (!sc || !deltaSec) return false;
  const before = sc.source_in || 0;
  sc.source_in = Math.max(0, before + deltaSec);
  followLane(p, id, sc.source_in - before, false);
  return true;
}

/** Cut a clip in two at `atFrames` (default the middle). Both halves stay one generated unit. */
export function split(p, id, atFrames, grid = LTX_GRID) {
  const at = index(p, id);
  if (at < 0) return false;
  const sc = p.scenes[at];
  const fps = effFps(sc, p);
  const frames = snapFrames(seconds(sc, p) * fps, "round", grid);          // as long as the clip shows: a render keeps the length it was made at
  const cut = snapFrames(atFrames != null ? atFrames : frames / 2, "round", grid);
  if (cut <= grid.step + grid.base || cut >= frames) return false;
  const cutSec = cut / fps;
  const unit = genUnitId(sc);
  const second = clone(sc);
  second.id = newId();
  second.gen_unit_id = unit;
  second.cut_offset_frames = (sc.cut_offset_frames || 0) + cut;
  second.frames = snapFrames(frames - cut, "round", grid);
  second.text = "";
  second.rating = ""; second.rated = {};
  if (sc.audio_separated) { const lane = trackFor(p, sc.id); second.audio_separated = false; second.audio_volume = lane && lane.volume != null ? lane.volume : 1; }       // the lane stays with the first half; the second plays its own sound
  sc.gen_unit_id = unit;
  // The seam between the halves is an internal hard cut: the outgoing edge now belongs to the second half.
  sc.frames = cut;
  sc.transition_frames = null; sc.video_transition = "";
  if (sc.gap_after_sec) sc.gap_after_sec = 0;            // so does the pause after the clip
  // The clip still fades once: in at its start, out at its end. Zoom, reverse and the looks go with each half.
  if (sc.effects) { sc.effects = { ...sc.effects }; delete sc.effects.fade_out; }
  if (second.effects) delete second.effects.fade_in;
  modeToTimeline(sc); modeToTimeline(second);
  const playsFromSource = isVideoClip(sc) || (sc.source && sc.source.type === "v2v" && sc.source.media_ref);
  if (playsFromSource) {
    const srcIn = sc.source_in || 0;
    const total = sc.source_dur != null ? sc.source_dur : frames / fps;
    sc.source_dur = cutSec;
    second.source_in = srcIn + cutSec;
    second.source_dur = Math.max(0.1, Math.min(second.frames / fps, total - cutSec));
  }
  p.scenes.splice(at + 1, 0, second);
  if (p.timeline_manually_ordered && Array.isArray(p.timeline_order)) {
    const oi = p.timeline_order.indexOf(sc.id);
    if (oi >= 0) p.timeline_order.splice(oi + 1, 0, second.id);
  }
  // The render survives the cut: the second half plays the same video from where the first ends.
  const renders = p.scene_renders || {};
  const r = renders[id];
  if (r && r.media) {
    delete r.durationSec;                       // a split is an explicit re-length: both halves go back to plan layout
    renders[second.id] = { media: r.media, inSec: (r.inSec || 0) + cutSec, renderPrompt: r.renderPrompt ? { ...r.renderPrompt } : null, ...(r.promptId ? { promptId: r.promptId } : {}) };
  }
  return second;
}
