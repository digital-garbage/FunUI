// The changes the Helper makes to scenes, their files, the timeline and the project's size: what it reads about them, and each change itself.
// The backend checked every call and wrote it out in one form (engine/modules/prompt_enhancer/helper_edits.py); the page may have changed since.
import { duplicateScene, clearReferences, FOR_ALL, referenceForAll, removeScene, useForAll, withGuides } from "../../shell/edits.js";
import { MAX_GUIDES, effFps, effFrames, sceneNo, snapFrames } from "../../shell/scenes.js";
import { MAX_REFERENCES, sceneReferences } from "../../shell/reference_wiring.js";
import { gridOf, sizeOf, takesReferences } from "../../shell/frame_grid.js";
import { clipById, clipsOf, endOf, insert, makeRoom, move, removeClips, split, trim } from "../../shell/clips.js";
import { applyEffect, applyTransition, clearTransition, effectNow, tags } from "../../shell/clipfx.js";
import { moveLane, removeTrack, splitTrack, trimLane } from "../../shell/audio.js";
import * as ov from "../../shell/overlays.js";
import { addAudioTrack, addVideoClip, mediaSeconds } from "../../shell/imports.js";
import { names } from "../../shell/bin.js";

const sec = (t) => (Number(t) || 0).toFixed(2);
const plural = (n, one) => `${n} ${one}${n === 1 ? "" : "s"}`;

// ---- what the model reads ----

const things = (pr) => [
  ...clipsOf(pr).map((k) => ({ at: "V", id: k.id, kind: "video", start: k.start_sec, end: endOf(k), says: [k.media_ref ? `the file "${names.get(k.media_ref) || k.media_ref}"` : sceneNo(pr, k.scene_id) ? `video of scene ${sceneNo(pr, k.scene_id)}` : "video of a scene that was removed",
    k.excluded && "left out of the render", (k.audio_volume ?? 1) !== 1 && `volume ${k.audio_volume}`, ...tags(k, pr)] })),
  ...(pr.audio_tracks || []).map((t) => ({ at: "A", id: t.id, kind: "sound", start: t.start_sec || 0, end: (t.start_sec || 0) + (t.source_dur ?? 1), says: [`"${t.label || "Audio"}"`, t.source_dur == null && "length unknown", (t.volume ?? 1) !== 1 && `volume ${t.volume}`,
    t.fade_in_sec > 0 && `fade in ${t.fade_in_sec} s`, t.fade_out_sec > 0 && `fade out ${t.fade_out_sec} s`] })),
  ...ov.overlaysOf(pr).map((o) => ({ at: "O", id: o.id, kind: o.kind === "text" ? "text" : "picture", start: o.start_sec || 0, end: (o.start_sec || 0) + (o.duration_sec || 0),
    says: [`"${String((o.kind === "text" ? o.text : o.label) || "").slice(0, 200)}"`, `middle at x ${+(o.x ?? 0.5).toFixed(2)}, y ${+(o.y ?? 0.5).toFixed(2)}`, o.kind === "text" && `font size ${o.font_size}, ${o.color}`] })),
];

/** What is on the timeline, each under a short name (V1, A1, O1). `known`: item id -> name; a name stays with its item for as long as the request runs. */
export function timelineOf(pr, known = new Map()) {
  const last = {};
  for (const n of known.values()) last[n[0]] = Math.max(last[n[0]] || 0, Number(n.slice(1)));
  return things(pr || {}).map((x) => {
    if (!known.has(x.id)) known.set(x.id, `${x.at}${last[x.at] = (last[x.at] || 0) + 1}`);
    const id = known.get(x.id);
    return { id, kind: x.kind, start: x.start, end: x.end, line: `${id} (${x.kind}, ${sec(x.start)} to ${sec(x.end)} s): ${x.says.filter(Boolean).join(", ")}` };
  });
}
export const timelineLines = (items) => (items.length ? items.map((x) => x.line).join("\n") : "(nothing yet)");

const sides = (ps) => {
  const out = {}, free = Boolean((((ps && ps.currentValues && ps.currentValues()) || {}).full_control || {}).enabled);
  for (const slot of (ps && ps.slots && ps.slots()) || []) for (const r of slot.roles || []) {
    const key = r.at === "project.video" && !r.drives && /width/i.test(r.input || "") ? "width" : r.at === "project.video" && !r.drives && /height/i.test(r.input || "") ? "height" : "";
    if (key && !out[key]) out[key] = { input: r.input, ...(!free && Array.isArray(r.sides) ? { step: r.sides[0], min: r.sides[1], max: r.sides[2] } : { step: 1, min: 1, max: 16384 }) };
  }
  return out;
};

/** What the backend needs to check a call: the files, the timeline, the effects, and what the model in use takes. */
export async function factsOf(app, known) {
  const slots = (app.pipeline && app.pipeline.slots && app.pipeline.slots()) || [], has = (at) => !slots.length || slots.some((s) => (s.roles || []).some((r) => r.at === at));
  const [bin, library] = await Promise.all([app.api.media, app.api.renderLibrary].map((f) => Promise.resolve().then(() => (f ? f.call(app.api) : null)).catch(() => null)));
  const media = [...((bin || {}).media || [])].sort((a, b) => (b.added || 0) - (a.added || 0));
  return { playhead: app.playhead ? app.playhead.at : null, media: media.map((m) => ({ id: m.id, name: m.name, kind: m.kind, tags: m.tags || [], width: m.width, height: m.height })), timeline: timelineOf(app.project.project, known).map(({ line: _line, ...x }) => x),
    library: { effects: ((library || {}).effects || []).filter((x) => x.id !== "reset"), video_transitions: (library || {}).video_transitions || [] }, size: sides(app.pipeline),
    takes: [...(!slots.length || takesReferences(slots) ? ["reference"] : []), ...["first_frame", "last_frame"].filter((k) => has(`assets.${k}`)), ...(has("assets.guide_1") ? ["guide_frame"] : [])] };
}

/** The lines about the timeline and the size for the project sheet. */
export function aboutProject(app, known) {
  const pr = app.project.project, [w, h] = sizeOf(pr, (app.pipeline && app.pipeline.slots && app.pipeline.slots()) || []);
  return `\nSize: ${w}x${h}.\nOn the timeline:\n${timelineLines(timelineOf(pr, known))}${app.playhead ? `\nThe playhead is at ${sec(app.playhead.at)} s.` : ""}`;
}

/** The changes after which the timeline is told anew. */
export const MOVES = new Set(["edit_timeline", "add_to_timeline", "arrange_scenes"]);

// ---- the changes ----

function arrange(project, a, sceneAt) {
  const pr = project.project, found = a.scenes.map((n) => (pr.scenes[sceneAt(n)] || {}).id);
  if (!found.every(Boolean)) return "no such scene";
  const before = a.after > 0 ? (pr.scenes[sceneAt(a.after)] || {}).id : null;
  if (a.after > 0 && !before) return "no such scene";
  const put = (p, list) => {
    const rest = p.scenes.filter((s) => !list.includes(s));
    rest.splice(before ? rest.findIndex((s) => s.id === before) + 1 : 0, 0, ...list);
    p.scenes = rest;
  };
  const scenes = (p) => found.map((id) => p.scenes.find((s) => s.id === id));
  const did = project.edit((p) => {
    if (a.action === "remove") return found.map((id) => removeScene(p, id)).some(Boolean);
    if (a.action === "leave_out" || a.action === "include") { scenes(p).forEach((s) => { s.excluded = a.action === "leave_out"; }); return true; }
    if (a.action === "duplicate") { const made = found.map((id) => duplicateScene(p, id)); if (a.after !== undefined) put(p, made); return true; }
    put(p, scenes(p));
    return true;
  });
  const n = plural(found.length, "scene");
  return did ? { remove: `${n} removed`, duplicate: `${n} duplicated`, leave_out: `${n} left out of Generate`, include: `${n} included in Generate`, move: `${n} moved` }[a.action] : "not changed: the scenes are gone";
}

const SINGLE = { first_frame: null, last_frame: null, resolution_source: "" };          // what a scene holds when it has none
const fieldOf = (use) => (use === "resolution_source" ? "source_image" : use);

/** Puts `media` into one scene as `use`. -> how many of them found no room */
function give(pr, sc, { use, how, media, at_seconds, strength }) {
  if (use in SINGLE) {
    if (how !== "remove") sc[fieldOf(use)] = media[0];
    else if (!media.length || media.includes(sc[fieldOf(use)])) sc[fieldOf(use)] = SINGLE[use];
    return 0;
  }
  if (use === "reference") {
    const own = sc.references || [], pins = pr.fixed_references || {};
    if (how === "remove") { sc.references = media.length ? own.filter((id) => !media.includes(id)) : []; return 0; }
    const next = [...new Set([...(how === "add" ? own : []), ...media.filter((id) => !(id in pins))])], room = Math.max(0, MAX_REFERENCES - Object.keys(pins).length);
    sc.references = next.slice(0, room);
    return Math.max(0, next.length - room);
  }
  const own = sc.guide_frames || [];
  if (how === "remove") { sc.guide_frames = media.length ? own.filter((g) => !media.includes(g.media)) : []; return 0; }
  const length = effFrames(sc, pr) / effFps(sc, pr), kept = how === "add" ? own.filter((g) => !media.includes(g.media)) : [];
  sc.guide_frames = withGuides(kept, media, length).map((g) => (media.includes(g.media) ? { ...g, ...(at_seconds !== undefined ? { at: Math.min(at_seconds, Math.round(length * 10) / 10) } : {}), ...(strength !== undefined ? { strength } : {}) } : g)).sort((x, y) => x.at - y.at);
  return Math.max(0, kept.length + media.length - MAX_GUIDES);
}

/** The same for every scene and those still to come, as "all scenes" in the media bin does it. */
function giveAll(pr, a) {
  if (a.use in SINGLE) {
    const key = fieldOf(a.use), fixed = FOR_ALL[key];
    if (a.how !== "remove") { if (pr[fixed] !== a.media[0]) useForAll(pr, key, a.media[0]); }
    else if (!a.media.length || a.media.includes(pr[fixed])) { pr[fixed] = null; if (pr.before_all) pr.before_all = { ...pr.before_all, [key]: {} }; }
  }
  if (a.use === "reference") {
    if (a.how === "set" || (a.how === "remove" && !a.media.length)) clearReferences(pr);
    const ids = (s) => sceneReferences(s, pr.fixed_references).ids, every = (id) => (pr.every_references || []).includes(id);
    if (a.how !== "remove") return a.media.filter((id) => !every(id)).reduce((n, id) => n + referenceForAll(pr, id, { has: (s) => ids(s).includes(id), room: (s) => ids(s).length < MAX_REFERENCES }).full, 0);
    a.media.filter(every).forEach((id) => referenceForAll(pr, id, { has: () => false, room: () => false }));
  }
  return pr.scenes.reduce((n, s) => n + give(pr, s, a), 0);
}

function setMedia(project, a, sceneAt, app) {
  const pr = project.project, every = !a.scenes, ids = every ? pr.scenes.map((s) => s.id) : a.scenes.map((n) => (pr.scenes[sceneAt(n)] || {}).id);
  const source = a.from_scene ? pr.scenes[sceneAt(a.from_scene)] : null;
  if (!ids.length || !ids.every(Boolean) || (a.from_scene && !source)) return "no such scene";
  let full = 0, did = 0;
  project.edit((p) => {
    const was = p.scenes.map((s) => JSON.stringify(s));
    if (!a.from_scene) full = every ? giveAll(p, a) : p.scenes.filter((s) => ids.includes(s.id)).reduce((n, s) => n + give(p, s, a), 0);
    else {
      const from = p.scenes.find((s) => s.id === source.id), uses = a.use === "everything" ? ["reference", "first_frame", "last_frame", "resolution_source", "guide_frame"] : [a.use];
      for (const s of p.scenes.filter((x) => ids.includes(x.id) && x !== from)) for (const use of uses) {
        if (use === "guide_frame") {
          const own = a.how === "add" ? (s.guide_frames || []).filter((g) => !(from.guide_frames || []).some((x) => x.media === g.media)) : [], all = [...own, ...(from.guide_frames || []).map((g) => ({ ...g }))];
          s.guide_frames = all.slice(0, MAX_GUIDES).sort((x, y) => x.at - y.at);
          full += Math.max(0, all.length - MAX_GUIDES);
        } else if (use === "reference") full += give(p, s, { use, how: a.how, media: from.references || [] });
        else if (a.how !== "add" || from[fieldOf(use)]) s[fieldOf(use)] = from[fieldOf(use)] || SINGLE[use];
      }
    }
    did = p.scenes.filter((s, i) => JSON.stringify(s) !== was[i]).length;
    return true;
  });
  if (app && app.selection && ids.length === 1) app.selection.pick(ids[0]);          // the media bin and the Scene tab show the picked scene
  const pinned = a.use === "reference" && a.how === "remove" && Object.keys(pr.fixed_references || {}).some((id) => !a.media.length || a.media.includes(id)) ? " Pinned references stay until they are unpinned in the media bin." : "";
  if (!did) return pinned ? `not changed:${pinned}` : full ? "not changed: there is no room for more files" : "Nothing had to change: it is like that already";
  return `Files of ${plural(did, "scene")} changed${full ? `, but ${plural(full, "file")} found no free place` : ""}.${pinned}`;
}

/** The item the model calls `name`. `known`: item id -> name. */
const itemOf = (pr, known, name) => {
  const id = ([...known].find(([, n]) => n === name) || [])[0], x = id && things(pr).find((t) => t.id === id);
  return x || null;
};

/** The words and look of an overlay in a call. */
const lookOf = (a) => Object.fromEntries(["text", "x", "y", "font_size", "color", "opacity"].filter((k) => a[k] !== undefined).map((k) => [k, a[k]]));

function applyItems(pr, a, items) {
  const videos = items.filter((x) => x.kind === "video").map((x) => x.id), of = (x) => (x.kind === "video" ? clipById(pr, x.id) : x.kind === "sound" ? (pr.audio_tracks || []).find((t) => t.id === x.id) : ov.find(pr, x.id));
  const slide = (x, d) => (x.kind === "sound" ? moveLane(pr, x.id, d) : ov.move(pr, x.id, d)), pull = (x, edge, d) => (x.kind === "video" ? trim(pr, x.id, edge, d) : x.kind === "sound" ? trimLane(pr, x.id, edge, d) : ov.trim(pr, x.id, edge, d));
  const every = (fn) => items.map((x) => Boolean(fn(x))).some(Boolean);
  switch (a.action) {
    case "move": {
      if (a.before) return insert(pr, videos, a.before === "end" ? Math.max(0, ...clipsOf(pr).map(endOf)) : a.beforeItem.start);
      const d = a.start_seconds - Math.min(...items.map((x) => x.start));          // several keep their distance
      if (Math.abs(d) < 0.001) return false;
      const moved = videos.length ? move(pr, videos, d) : false;
      return items.filter((x) => x.kind !== "video").map((x) => slide(x, d)).some(Boolean) || moved;
    }
    case "trim": {
      const [x] = items, longer = a.end_seconds > x.end;
      const start = () => Math.abs(a.start_seconds - x.start) > 0.001 && pull(x, "in", a.start_seconds - x.start), end = () => Math.abs(a.end_seconds - x.end) > 0.001 && pull(x, "out", a.end_seconds - x.end);
      const done = (longer ? [end, start] : [start, end]).map((f) => Boolean(f()));          // the wider place first, or the two edges would meet
      return done.some(Boolean);
    }
    case "cut": return every((x) => (x.kind === "video" ? split(pr, x.id, a.at_seconds) : x.kind === "sound" ? splitTrack(pr, x.id, a.at_seconds) : ov.split(pr, x.id, a.at_seconds)));
    case "remove": {
      const gone = videos.length ? removeClips(pr, videos) : false;
      return items.filter((x) => x.kind !== "video").map((x) => (x.kind === "sound" ? removeTrack(pr, x.id) : ov.remove(pr, x.id))).some(Boolean) || gone;
    }
    case "leave_out": case "include": return every((x) => { const k = of(x), was = Boolean(k.excluded); k.excluded = a.action === "leave_out"; return was !== k.excluded; });
    case "volume": return every((x) => { const k = of(x), key = x.kind === "video" ? "audio_volume" : "volume", was = k[key] ?? 1; k[key] = a.value; return was !== a.value; });
    case "effect": return every((x) => {
      const k = of(x), was = JSON.stringify(k);
      if (x.kind === "sound") { const key = `${a.effect}_sec`; if (a.value > 0) k[key] = a.value; else delete k[key]; }
      else if (["blur", "fade_in", "fade_out", "crop"].includes(a.effect)) applyEffect(k, a.effect, a.value);
      else if (Boolean(effectNow(k, a.effect)) !== a.value > 0) applyEffect(k, a.effect);          // a switch: applying it again turns it off
      return JSON.stringify(k) !== was;
    });
    case "transition": return every((x) => { const k = of(x), was = JSON.stringify(k); if (a.transition === "none") clearTransition(k); else applyTransition(k, a.item || { id: a.transition }, a.value); return JSON.stringify(k) !== was; });
    case "change_overlay": { const look = lookOf(a); return every((x) => { const was = JSON.stringify(of(x)); ov.update(pr, x.id, look); return JSON.stringify(of(x)) !== was; }); }
    default: return false;
  }
}

function editTimeline(project, a, known, transitions) {
  const pr = project.project, items = a.items.map((n) => itemOf(pr, known, n)), beforeItem = a.before && a.before !== "end" ? itemOf(pr, known, a.before) : null;
  if (!items.every(Boolean) || (a.before && a.before !== "end" && !beforeItem)) return "not changed: that is not on the timeline any more";
  const call = { ...a, beforeItem, item: (transitions || []).find((t) => t.id === a.transition) }, blend = a.action === "transition" && a.transition !== "none" && items.filter((x) => { const all = clipsOf(pr), k = clipById(pr, x.id); return !all.some((o) => o !== k && Math.abs(o.start_sec - endOf(k)) < 0.05); });
  if (blend && blend.length === items.length) return "not changed: no video follows right after it, so there is nothing to blend into";
  if (!project.edit((p) => applyItems(p, call, items))) return a.action === "cut" ? "not changed: it cannot be cut there" : a.action === "trim" ? "not changed: there is no more of the file, or something is in the way" : "Nothing had to change: it is like that already";
  return `${{ move: "Moved", trim: "Trimmed", cut: "Cut", remove: "Removed", leave_out: "Left out of the render:", include: "Included in the render:", volume: "Volume set:", effect: "Effect changed:", transition: "Transition changed:", change_overlay: "Changed" }[a.action]} ${a.items.join(", ")}`;
}

async function addItem(project, a, known, app) {
  const pid = project.project.id, here = () => project.project && project.project.id === pid, gone = "not done: another project was opened";
  const at = a.at_seconds ?? (app && app.playhead ? app.playhead.at : 0), look = lookOf(a);
  if (a.kind === "text" || a.kind === "picture") {
    const made = project.edit((p) => { const o = a.kind === "text" ? ov.addText(p, at, look) : ov.addImage(p, a.media, a.name, at); ov.update(p, o.id, { ...look, ...(a.seconds ? { duration_sec: a.seconds } : {}) }); return o; });
    return made ? `Added ${a.kind === "text" ? "the text" : a.name}` : "not changed";
  }
  const asset = { id: a.media, name: a.name, kind: a.kind === "sound" ? "audio" : "video" }, long = await mediaSeconds(app, asset);
  if (!here()) return gone;
  if (a.kind === "sound") return project.edit((p) => addAudioTrack(p, asset, at, long)) ? `Added ${a.name}` : "not changed";
  const next = a.before ? itemOf(project.project, known, a.before) : null;
  if (a.before && !next) return "not changed: that is not on the timeline any more";
  const made = project.edit((p) => {
    if (next) makeRoom(p, next.start, long > 0 ? long : (p.num_frames_per_scene || 97) / (p.frame_rate || 25));
    return addVideoClip(p, asset, long, next ? next.start : a.at_seconds ?? null);
  });
  return made ? `Added ${a.name}` : "not changed";
}

function setProject(project, a, ps) {
  const slots = (ps && ps.slots && ps.slots()) || [], known = sides(ps), said = [], grid = gridOf(slots) || undefined;
  for (const key of ["width", "height"]) if (a[key] !== undefined && !known[key]) return `not changed: the pipeline takes no ${key} from the project`;
  project.edit((p) => {
    for (const key of ["width", "height"]) if (a[key] !== undefined) {
      const { input, step, min, max } = known[key];
      p.video = { ...(p.video || {}), [input]: Math.min(max, Math.max(min, Math.round(a[key] / step) * step)) };
      said.push(`${key} ${p.video[input]}`);
    }
    if (a.frame_rate !== undefined) { p.frame_rate = a.frame_rate; said.push(`${a.frame_rate} frames per second`); }
    if (a.clip_seconds !== undefined) {
      p.num_frames_per_scene = snapFrames(a.clip_seconds * (Number(p.frame_rate) || 25), "round", grid);
      const own = p.scenes.filter((s) => s.frames_mode === "custom").length;
      said.push(`default scene length ${sec(p.num_frames_per_scene / (Number(p.frame_rate) || 25))} s${own ? ` (${plural(own, "scene")} with an own length ${own === 1 ? "keeps" : "keep"} it)` : ""}`);
    }
    return true;
  });
  return `Project set: ${said.join(", ")}`;
}

/** Makes one of these changes. `sceneAt(n)`: the place in the plan of the scene the model calls number n; `known`: item id -> name. -> what was done, or undefined when the call is not one of them. */
export function applyChange(project, ev, { ps, app, sceneAt, known }) {
  const a = ev.args || {};
  timelineOf(project.project, known);
  if (ev.tool === "arrange_scenes") return arrange(project, a, sceneAt);
  if (ev.tool === "set_scene_media") return setMedia(project, a, sceneAt, app);
  if (ev.tool === "edit_timeline") {
    if (a.action !== "transition" || !app || !app.api || !app.api.renderLibrary) return editTimeline(project, a, known);
    const pid = project.project.id;
    return app.api.renderLibrary().catch(() => ({})).then((l) => (project.project && project.project.id === pid ? editTimeline(project, a, known, l.video_transitions) : "not done: another project was opened"));
  }
  if (ev.tool === "add_to_timeline") return addItem(project, a, known, app);
  if (ev.tool === "set_project") return setProject(project, a, ps);
  return undefined;
}

/** What the card adds to the change: the scenes that go, the videos that would be replaced. -> lines */
export async function aboutChange(project, ev, { app, sceneAt, known }) {
  const pr = project.project, a = ev.args || {};
  timelineOf(pr, known);
  if (ev.tool === "arrange_scenes") {
    const said = a.scenes.map((n) => pr.scenes[sceneAt(n)]).filter(Boolean).map((s) => `Scene ${sceneNo(pr, s.id)}: ${(s.text || "").trim().slice(0, 200) || "(empty)"}`);
    return a.action === "remove" ? [...said, "Their videos stay on the timeline."] : said;
  }
  if (ev.tool === "edit_timeline") {
    const items = a.items.map((n) => itemOf(pr, known, n));
    if (!items.every(Boolean)) return [];
    const list = timelineOf(pr, known), said = [...a.items, a.before].map((n) => (list.find((t) => t.id === n) || {}).line).filter(Boolean);
    if (a.action !== "move" || a.before) return said;
    const copy = JSON.parse(JSON.stringify(pr));
    applyItems(copy, a, items);
    return [...said, ...replaced(pr, copy, known, items.map((x) => x.id))];
  }
  if (ev.tool === "add_to_timeline" && a.kind === "video" && a.at_seconds !== undefined && !a.before) {
    const long = await mediaSeconds(app, { id: a.media, kind: "video" }), copy = JSON.parse(JSON.stringify(project.project));
    addVideoClip(copy, { id: a.media, kind: "video" }, long, a.at_seconds);
    return replaced(project.project, copy, known, []);
  }
  return [];
}
function replaced(pr, next, known, own) {
  const lost = clipsOf(pr).filter((k) => !own.includes(k.id)).map((k) => { const now = clipById(next, k.id); return [k, !now ? "all" : now.dur_sec < k.dur_sec - 0.001 || now.start_sec !== k.start_sec ? "a part" : ""]; }).filter(([, how]) => how);
  return lost.map(([k, how]) => `This replaces ${how} of ${known.get(k.id)}.`);
}
