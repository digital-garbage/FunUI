// The Story: every generated scene's prompt as one box, a marker word between scenes. Pure half (applyStory) here;
// the box itself is in index.js. Scene.text stays the truth; the story is a second way to edit it.
import { removeScene, startsWith } from "./edits.js";

const norm = (t) => String(t || "").replace(/\s+/g, " ").trim();
const newId = () => "c" + Math.random().toString(36).slice(2, 10) + Date.now().toString(36);

/** The scenes the story shows: all but the left-out ones, in plan order. */
export const storyRoots = (p) => (p.scenes || []).filter((sc) => !sc.excluded);

export const joinStory = (p, marker = "qcut") => {
  const roots = storyRoots(p);
  return marker ? roots.map((s) => (s.text || "").trim()).join(`\n${marker}\n`) : (roots[0]?.text || "");
};

/** Without cut words, edit the first scene and leave all other scenes intact. */
export function applyUnsplitStory(p, text) {
  const first = storyRoots(p)[0];
  if (!first) return applyStory(p, [text]);
  if (first.text === text) return false;
  first.text = text;
  return true;
}

const words = (t) => new Set(String(t).toLowerCase().match(/[\p{L}\p{N}]+/gu) || []);
const likeness = (a, b) => { const x = words(a), y = words(b); let n = 0; for (const w of x) if (y.has(w)) n += 1; return x.size + y.size - n ? n / (x.size + y.size - n) : 0; };

/** For each new part, the index of the old root that owns its content (-1: none). Exact text first (nearest position
 *  breaking ties), then the closest wording among the rest (a scene that was edited AND moved), then the leftovers in
 *  order. A reorder or insert keeps every unchanged scene's render and anchor. */
export function match(parts, roots) {
  const out = parts.map(() => -1), used = roots.map(() => false);
  parts.forEach((t, i) => {
    if (!t) return;
    let best = -1;
    roots.forEach((r, ri) => { if (!used[ri] && r === t && (best < 0 || Math.abs(ri - i) < Math.abs(best - i))) best = ri; });
    if (best >= 0) { out[i] = best; used[best] = true; }
  });
  const pairs = [];
  parts.forEach((t, i) => { if (out[i] < 0 && t) roots.forEach((r, ri) => { if (!used[ri]) { const s = likeness(t, r); if (s >= 0.3) pairs.push({ i, ri, s }); } }); });
  pairs.sort((a, b) => b.s - a.s || Math.abs(a.ri - a.i) - Math.abs(b.ri - b.i));
  for (const { i, ri } of pairs) if (out[i] < 0 && !used[ri]) { out[i] = ri; used[ri] = true; }
  let at = 0;
  parts.forEach((_, i) => { if (out[i] >= 0) return; while (at < roots.length && used[at]) at += 1; if (at < roots.length) { out[i] = at; used[at] = true; } });
  return out;
}

/** What the person is looking at in the Story: each shown scene's id and text. A scene is followed by its id through
 *  edits and moves; its words alone never decide who it is (two scenes can say the same, and a scene can be rewritten). */
export const shownStory = (p) => storyRoots(p).map((r) => ({ id: r.id, text: r.text || "" }));

/** The first scene whose own text holds a cut word: the story would show it as two scenes. */
export const clash = (p, words) => {
  if (!words.length) return null;
  const re = new RegExp(`(?<![\\p{L}\\p{N}_])(?:${words.map((w) => w.trim().split(/\s+/).map((x) => x.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("[^\\S\\v\\f\\r\\n\\x1c-\\x1e\\u0085\\u2028\\u2029]+")).join("|")})(?![\\p{L}\\p{N}_])`, "iu");
  return storyRoots(p).find((s) => re.test(s.text || "")) || null;
};

/** The box was emptied: every prompt it showed is empty now. The scenes stay, with their clips and takes. `seen` as in applyStory. -> how many prompts were emptied. */
export function clearStory(p, shown = null, seen = []) {
  const base = shown && shown.length ? shown : shownStory(p), roots = storyRoots(p).filter((r) => base.some((b) => b.id === r.id));
  const said = roots.filter((r) => (r.text || "").trim());
  said.forEach((r) => { r.text = ""; });
  seen.push(...roots.map((r) => ({ id: r.id, text: "" })));
  return said.length;
}

/** Make the plan say `parts` (the story split at its markers). Scenes that no part owns are removed,
 *  as Remove does (their videos stay on the timeline); parts nothing owns become new scenes. Plan order only moves when the parts were reordered.
 *  `shown` may be older than the plan (another window changed it): a scene it does not know is left alone, and a part that still says what
 *  was shown does not write over a newer text. `seen` is filled with what the box shows from now on. -> true when anything changed. */
export function applyStory(p, parts, shown = null, seen = []) {
  if (!parts.some((t) => String(t).trim())) return false;        // an emptied box is not an instruction to delete everything (clearStory)
  const before = JSON.stringify(p);
  const roots = storyRoots(p);
  // Parts are matched against what the box showed (its ids), then each hit is turned back into the scene with that id.
  // A shown scene that is gone from the plan (removed elsewhere meanwhile) owns nothing.
  const base = shown && shown.length ? shown : shownStory(p);
  const hit = match(parts.map(norm), base.map((r) => norm(r.text)));
  const owner = hit.map((k) => (k < 0 ? -1 : roots.findIndex((r) => r.id === base[k].id)));
  roots.forEach((r, i) => { if (!owner.includes(i) && base.some((b) => b.id === r.id)) removeScene(p, r.id); });
  const kept = parts.map((_, i) => (owner[i] >= 0 ? roots[owner[i]] : null));
  kept.forEach((r, i) => { if (r && (r.text || "").trim() !== parts[i] && (base[hit[i]].text || "").trim() !== parts[i]) r.text = parts[i]; });
  const made = new Map();
  parts.forEach((text, i) => { if (!kept[i]) made.set(i, { id: newId(), text, source: { type: "carry" }, excluded: false, frames_mode: "project", fps_mode: "project", ...startsWith(p) }); });
  seen.push(...parts.map((text, i) => ({ id: (kept[i] || made.get(i)).id, text })));
  const owned = owner.filter((o) => o >= 0);
  if (owned.some((o, k) => k && o < owned[k - 1])) {                 // the parts were reordered: the scenes move, into the slots the story's scenes held
    const fill = parts.map((_, i) => kept[i] || made.get(i));
    const keep = new Set(kept.filter(Boolean).map((s) => s.id));
    const out = []; let n = 0;
    for (const s of p.scenes) { if (keep.has(s.id)) { if (n < fill.length) out.push(fill[n++]); } else out.push(s); }
    p.scenes = out.concat(fill.slice(n)).filter((s, k, all) => all.indexOf(s) === k);
  } else {
    parts.forEach((_, i) => {                                         // new scenes go right after the previous part's scene
      if (!made.has(i)) return;
      const prev = parts.slice(0, i).map((__, k) => k).reverse().find((k) => kept[k] || made.has(k));
      const anchor = prev === undefined ? -1 : p.scenes.indexOf(kept[prev] || made.get(prev));
      p.scenes.splice(anchor + 1, 0, made.get(i));
    });
  }
  return JSON.stringify(p) !== before;
}
