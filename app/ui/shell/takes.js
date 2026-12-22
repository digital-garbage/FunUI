// Takes: every render of a scene stays in project.scene_variants; stepping puts another one on the clip.
import { sameTake, takeAt } from "./renders.js";
import { effFps, genUnitId, unitRoot } from "./scenes.js";

/** The render a scene gets from its unit's one clip: a cut half plays from where its half begins. */
export const renderFor = (sc, p, media, unitSec, promptId, text, expandedText, seed) => ({ media, ...(promptId ? { promptId } : {}), ...(Number.isInteger(seed) ? { seed } : {}), ...(typeof text === "string" ? { text } : {}), ...(typeof expandedText === "string" ? { expandedText } : {}), inSec: (sc.cut_offset_frames || 0) / effFps(sc, p),
  ...((sc.frames_mode || "project") === "project" ? { durationSec: unitSec } : {}) });

/** The scene whose renders the unit shares, its takes (oldest first), and where the clip's own render sits among them (-1: none). */
export function takesOf(p, scene) {
  const head = unitRoot(p, genUnitId(scene)) || scene;
  const all = (p.scene_variants || {})[head.id] || [];
  const list = all.filter((t, i) => all.findIndex((x) => sameTake(x, t)) === i || !t.media);          // one video listed twice would make every step onto its second place land on the first
  const now = (p.scene_renders || {})[head.id];
  const at = takeAt(list, now);
  return { head, list, at };
}

/** Put take number `to` on every clip of the unit, keeping each one's rating with it. -> true when something moved. */
export function pickTake(p, scene, to) {
  const { head, list, at } = takesOf(p, scene);
  if ((at < 0 && (p.scene_renders || {})[head.id]) || to < 0 || to >= list.length || to === at) return false;
  if (at >= 0) { list[at].rating = head.rating || ""; list[at].rated = head.rated || {}; }          // the file of the one on the clip may be gone: the others can still be picked
  const take = list[to];
  p.scenes.filter((s) => genUnitId(s) === genUnitId(head)).forEach((s) => {
    const r = (p.scene_renders ||= {})[s.id];
    if (!r) p.scene_renders[s.id] = renderFor(s, p, take.media, take.secs, take.promptId, take.text, take.expandedText, take.seed);
    else p.scene_renders[s.id] = { ...r, media: take.media, promptId: take.promptId, seed: take.seed, text: take.text, expandedText: take.expandedText, ...(take.secs && r.durationSec !== undefined ? { durationSec: take.secs } : {}) };       // a take made at another length plays at its own
  });
  head.rating = take.rating || ""; head.rated = take.rated || {};
  return true;
}

/** The take `dir` steps from the clip's current one. */
export function stepTake(p, scene, dir) {
  return pickTake(p, scene, takesOf(p, scene).at + dir);
}
