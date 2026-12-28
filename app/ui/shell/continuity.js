// Which video a shot continues from: the one of the scene right before it.
import { endOf, clipsOf } from "./clips.js";
import { sameTake } from "./renders.js";
import { planSeconds } from "./scenes.js";

/** -> { sceneId, render: { media, inSec }, dur, reverse } for the video a shot should continue from, or { why } when there is nothing to continue from.
 *  It is the current take of the scene before, up to where its last piece on Video 1 ends; a take that is not on Video 1 is used whole. */
export function previousClip(p, scene) {
  const at = (p.scenes || []).findIndex((s) => s.id === scene.id), prev = p.scenes[at - 1];
  if (at <= 0) return { why: "it is the first scene", quiet: true };
  if (prev.excluded) return { why: "the scene before it is left out" };
  const render = (p.scene_renders || {})[prev.id];
  if (!(render && render.media)) return { why: "the scene before it has no video yet" };
  const piece = clipsOf(p).filter((k) => k.scene_id === prev.id && sameTake(k, render)).sort((a, b) => endOf(a) - endOf(b)).at(-1);
  return { sceneId: prev.id, render: { media: render.media, inSec: piece ? piece.in_sec : 0 }, dur: piece ? piece.dur_sec : render.durationSec ?? planSeconds(prev, p), reverse: Boolean(piece && (piece.effects || {}).reverse) };       // a reversed clip ends on its render's first picture
}
