// Taking back one change the helper made. What the change touched is compared before and after it, and only that is put back:
// whatever the person changed since, there or elsewhere, stays.
import { sameTake } from "../../shell/renders.js";

const clone = (v) => (v === undefined ? undefined : JSON.parse(JSON.stringify(v)));
const text = (v) => JSON.stringify(v, (_k, x) => (x && typeof x === "object" && !Array.isArray(x) ? Object.fromEntries(Object.entries(x).sort(([a], [b]) => (a < b ? -1 : 1))) : x));
const same = (a, b) => text(a) === text(b);
const plain = (v) => Boolean(v) && typeof v === "object" && !Array.isArray(v);
const idOf = (x) => (plain(x) ? x.id ?? x.name : undefined);
const listed = (v) => Array.isArray(v) && v.every((x) => idOf(x) !== undefined);

/** `item`, a thing the change made, without what the server filled in after it (`filled`: item id -> those fields). */
const bare = (item, made, filled = {}) => { const own = filled[idOf(item)] || {}; return Object.fromEntries(Object.entries(item).filter(([k, v]) => !(made[k] === undefined && k in own && same(v, own[k])))); };

/** `now` with the step `before` to `after` taken out. `kept.n` counts the places left as they are because they were changed again since. */
export function takeOut(now, before, after, kept, filled) {
  if (same(before, after) || same(now, before)) return now;
  if (same(now, after)) return clone(before);
  if (plain(now) && plain(before) && plain(after)) {
    const out = { ...now };
    for (const key of new Set([...Object.keys(before), ...Object.keys(after)])) {
      const v = takeOut(now[key], before[key], after[key], kept, filled);
      if (v === undefined) delete out[key]; else out[key] = v;
    }
    return out;
  }
  if (listed(now) && listed(before) && listed(after)) {
    const find = (list, id) => list.find((x) => idOf(x) === id), out = [];
    for (const item of now) {
      const id = idOf(item), was = find(before, id), made = find(after, id);
      if (!made) out.push(item);                                         // the person's own, added since
      else if (was) out.push(takeOut(item, was, made, kept, filled));
      else if (!same(bare(item, made, filled), made)) { kept.n += 1; out.push(item); }       // added by the change and worked on since
    }
    before.forEach((item, i) => {                                       // removed by the change: back after what it stood behind
      if (find(after, idOf(item)) || find(now, idOf(item))) return;
      const ahead = before.slice(0, i).reverse().map((x) => out.findIndex((y) => idOf(y) === idOf(x))).find((k) => k >= 0);
      out.splice(ahead === undefined ? 0 : ahead + 1, 0, clone(item));
    });
    const ids = (list) => list.map(idOf).join("\n");
    if (ids(now) === ids(after)) out.sort((a, b) => { const at = (x) => { const k = before.findIndex((y) => idOf(y) === idOf(x)); return k < 0 ? before.length : k; }; return at(a) - at(b); });
    return out;
  }
  kept.n += 1;
  return now;
}

/** `next`, the project with a change taken out, with every video that was finished since `before`: a result is no part of the change. */
function keepMade(next, pr, before) {
  for (const { id } of before.scenes || []) {
    const had = (before.scene_variants || {})[id] || [], made = ((pr.scene_variants || {})[id] || []).filter((t) => !had.some((h) => sameTake(h, t)));
    if (!made.length || !(next.scenes || []).some((s) => s.id === id)) continue;
    const takes = [...((next.scene_variants || {})[id] || [])], on = (pr.scene_renders || {})[id];
    for (const t of made) if (!takes.some((x) => sameTake(x, t))) takes.push(clone(t));
    next.scene_variants = { ...next.scene_variants, [id]: takes };
    if (made.some((t) => sameTake(t, on))) next.scene_renders = { ...next.scene_renders, [id]: clone(on) };
  }
  // A video that landed meanwhile keeps the row as it is now: what it replaced would otherwise come back on top of it.
  const had = new Set((before.video_clips || []).map((k) => k.id)), known = [...Object.values(before.scene_variants || {}).flat(), ...(before.video_clips || [])];          // a half of a cut video is no new one
  if ((pr.video_clips || []).some((k) => !had.has(k.id) && k.scene_id && k.media && !known.some((t) => sameTake(t, k)))) next.video_clips = clone(pr.video_clips);
  return next;
}

const library = async (api) => (((await api.shortcuts()) || {}).shortcuts || []);
const SHORTCUTS = new Set(["edit_shortcuts"]);
const PIPELINE = new Set(["set_setting", "set_node_inputs", "edit_prompt"]);

/** Everything `tools` can touch, as it is now. The project's own copy of the pipeline is left out: the pipeline is put back as the pipeline. */
async function look(tools, { project, ps, api }) {
  const has = (set) => tools.some((t) => set.has(t));
  const { models: _m, updated_at: _u, ...doc } = project.project;
  return { doc: tools.some((t) => !SHORTCUTS.has(t) && !PIPELINE.has(t) && t !== "set_cut_words") ? clone(doc) : null,       // else a clip that lands meanwhile would look like a part of the change
    slots: has(PIPELINE) && ps ? Object.fromEntries((ps.slots() || []).map((s) => [s.id, clone(s.inputs || {})])) : null,
    values: has(PIPELINE) && ps && ps.currentValues ? clone(ps.currentValues()) : null,
    shortcuts: has(SHORTCUTS) && api.shortcuts ? clone(await library(api)) : null,
    words: tools.includes("set_cut_words") && api.storyMarkers ? clone(await api.storyMarkers()) : null };
}

/** Make a change (`make`) and learn how to take it back. -> { result, undo }: `undo()` answers { said: what to show after the line, left: whether something changed again since was left as it is }; null when nothing it can put back changed. */
export async function watched(tools, on, make) {
  const { project, ps, api } = on, pid = project.project.id;
  let before = null;
  try { before = await look(tools, on); } catch { /* the change matters more than the way back */ }
  const result = await make();
  let after = null;
  try { after = before && await look(tools, on); } catch { /* as above */ }
  if (!after || same(before, after) || !project.project || project.project.id !== pid) return { result, undo: null };          // another project was opened meanwhile: what is there now is no part of the change
  return { result, undo: async () => {
    if (!project.project || project.project.id !== pid) throw new Error("open the project it was made in first");
    const kept = { n: 0 };
    if (after.doc && !same(before.doc, after.doc)) project.edit((pr) => {
      const next = keepMade(takeOut({ ...pr }, before.doc, after.doc, kept, project.filled), pr, before.doc);
      for (const key of Object.keys(pr)) if (!(key in next)) delete pr[key];
      Object.assign(pr, next);
      return true;
    });
    if (after.values) for (const [id, own] of Object.entries(after.values)) for (const [name, value] of Object.entries(own || {})) {
      const was = (before.values[id] || {})[name], now = (ps.currentValues()[id] || {})[name];
      if (same(was, value) || same(now, was)) continue;
      if (!same(now, value)) kept.n += 1; else await ps.setModuleValue(id, name, was);
    }
    if (after.slots) {
      const inputs = {}, live = Object.fromEntries((ps.slots() || []).map((s) => [s.id, s.inputs || {}])), blob = (v) => typeof v === "string" && /^\s*\{/.test(v);       // the module settings travel as one text: they went back above, one by one
      for (const [id, own] of Object.entries(after.slots)) for (const [name, value] of Object.entries(own)) {
        const was = (before.slots[id] || {})[name];
        if (same(was, value) || (blob(was) && blob(value)) || (live[id] && same(live[id][name] ?? "", was ?? ""))) continue;
        if (!live[id] || !same(live[id][name], value)) kept.n += 1; else (inputs[id] ||= {})[name] = was === undefined ? "" : was;
      }
      if (Object.keys(inputs).length) await ps.save({ inputs });
    }
    const bad = (after.values || after.slots) && ps.saveNotes && ps.saveNotes().find((n) => /^could not save/i.test(String(n)));
    if (bad) throw new Error(String(bad));
    if (after.shortcuts) {
      const now = await library(api), get = (list, name) => list.find((x) => x.name === name);
      const renamed = (item) => { const k = before.shortcuts.indexOf(item), to = after.shortcuts[k]; return before.shortcuts.length === after.shortcuts.length && !get(after.shortcuts, item.name) && to && !get(before.shortcuts, to.name) ? to.name : null; };
      const moved = new Set(before.shortcuts.map(renamed).filter(Boolean));
      for (const item of after.shortcuts) if (!get(before.shortcuts, item.name) && !moved.has(item.name) && get(now, item.name)) {
        if (same(get(now, item.name), item)) await api.deleteShortcut(item.name); else kept.n += 1;
      }
      for (const item of before.shortcuts) {
        const as = renamed(item) || item.name, made = get(after.shortcuts, as), live = get(now, as);
        if (same(item, made) || same(get(now, item.name), item)) continue;
        if (made ? same(live, made) : !live) await api.saveShortcut(clone(item), made ? as : undefined); else kept.n += 1;
      }
    }
    if (after.words && !same(before.words, after.words)) {
      const words = await api.storyMarkers();
      if (same(words, after.words)) await api.saveStoryMarkers(before.words.markers || before.words); else if (!same(words, before.words)) kept.n += 1;
    }
    return { said: kept.n ? "undone, except what was changed again since" : "undone", left: kept.n > 0 };
  } };
}
