// Changes to a project's scenes, as plain functions on the open project: `project.edit((p) => addScene(p))`.
// Each mutates in place and answers truthy when it changed something. They know what a scene IS and nothing about the screen;
// the videos on the timeline are clips.js.
import { MAX_GUIDES } from "./scenes.js";
import { keepRating } from "./takes.js";

const newId = () => "c" + Math.random().toString(36).slice(2, 10) + Date.now().toString(36);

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

/** A copy of one scene on the end of the plan, where no other scene's place on Video 1 moves. What it asks for is copied; its takes and rating are not. */
export function duplicateScene(p, id) {
  const from = (p.scenes || []).find((s) => s.id === id);
  if (!from) return null;
  const sc = { ...JSON.parse(JSON.stringify(from)), id: newId(), rating: "", rated: {} };
  p.scenes.push(sc);
  for (const [key, kept] of Object.entries(p.before_all || {})) {          // what it goes back to when "all scenes" is taken off again
    if (key === "references") for (const ids of Object.values(kept)) { if (ids.includes(id)) ids.push(sc.id); }
    else if (id in kept) kept[sc.id] = kept[id];
  }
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
  return { videos: count([...(p.video_clips || []).map((k) => k.media_ref), ...(p.scenes || []).map((s) => (s.source || {}).media_ref)]),
    sounds: count((p.audio_tracks || []).flatMap((t) => [t.media_ref, t.pinned_bin_ref])),
    pictures: count((p.overlay_tracks || []).map((o) => o.media_ref)) };
}

/** Remove one scene, its takes and its plan. The videos it made stay on Video 1. */
export function removeScene(p, id) {
  const sc = (p.scenes || []).find((s) => s.id === id);
  if (!sc) return false;
  keepRating(p, sc);
  p.scenes = p.scenes.filter((s) => s.id !== id);
  if (p.scene_renders) delete p.scene_renders[id];
  return true;
}
