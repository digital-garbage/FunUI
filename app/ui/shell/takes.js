// Takes: every render of a scene stays in project.scene_variants; the scene's current one is in project.scene_renders. The videos on Video 1
// (clips.js) play one of them each: this is where a new take lands there, and where another take is put in its place.
import { clipById, endOf, overwrite, place } from "./clips.js";
import { sameTake, takeAt } from "./renders.js";
import { planSeconds, startOf } from "./scenes.js";

/** What a scene keeps of a take as its current render. `frames` and `fps`: what it was asked for, so its length can be told for the next one. */
export const renderFor = ({ media, secs, promptId, text, expandedText, seed, frames, fps }) => ({ media, ...(promptId ? { promptId } : {}), ...(Number.isInteger(seed) ? { seed } : {}), ...(typeof text === "string" ? { text } : {}),
  ...(typeof expandedText === "string" ? { expandedText } : {}), ...(secs > 0 ? { durationSec: secs } : {}), ...(frames ? { frames } : {}), ...(fps ? { fps } : {}) });

/** The scene's takes (oldest first), and where its current render sits among them (-1: none). `clip`: a video on Video 1, whose own take is meant instead. */
export function takesOf(p, scene, clip = null) {
  const all = (scene && (p.scene_variants || {})[scene.id]) || [];
  const list = all.filter((t, i) => all.findIndex((x) => sameTake(x, t)) === i || !t.media);          // one video listed twice would make every step onto its second place land on the first
  return { head: scene, list, at: takeAt(list, clip || (scene && (p.scene_renders || {})[scene.id])) };
}

/** The rating stands on the scene while its take is the current one: write it to the take, before another becomes current or the scene goes. */
export function keepRating(p, scene) {
  const { list, at } = takesOf(p, scene);
  if (at >= 0) Object.assign(list[at], { rating: scene.rating || "", rated: scene.rated || {} });
}

/** What a video on Video 1 plays, and where its rating is written -> { scene (null when it was removed), holder: { rating, rated }, render } or null for a file of the media bin. */
export function takeOfClip(p, clip) {
  if (!clip || !clip.media) return null;
  const scene = (p.scenes || []).find((s) => s.id === clip.scene_id) || null, now = scene && (p.scene_renders || {})[scene.id];
  if (now && sameTake(now, clip)) return { scene, holder: scene, render: { ...now, inSec: clip.in_sec } };
  const { list, at } = takesOf(p, scene || { id: clip.scene_id }, clip), holder = list[at];
  return holder ? { scene, holder, render: { media: clip.media, promptId: holder.promptId, text: holder.text, expandedText: holder.expandedText, seed: holder.seed, inSec: clip.in_sec } } : null;
}

const lengthOf = (p, scene, take) => (take.secs > 0 ? take.secs : planSeconds(scene, p));
const fieldsOf = (p, scene, take) => ({ scene_id: scene.id, media: take.media, media_ref: null, promptId: take.promptId || null, seed: Number.isInteger(take.seed) ? take.seed : null, file_sec: lengthOf(p, scene, take) });

/** Where a finished take of the scene goes: { start, dur }. */
export const landingOf = (p, scene, take) => ({ start: startOf(p, scene.id), dur: lengthOf(p, scene, take) });
/** Put a finished take on Video 1 where its scene starts, over whatever is there. -> { clip, replaced } */
export const land = (p, scene, take) => place(p, { ...fieldsOf(p, scene, take), dur_sec: lengthOf(p, scene, take) }, startOf(p, scene.id));

/** Put another take on a video: a whole one takes the new length (over what follows, when it is longer), a cut piece keeps its place in time. */
function replay(p, k, scene, take) {
  const whole = k.in_sec < 0.001 && k.file_sec != null && Math.abs(k.dur_sec - k.file_sec) < 0.05, now = fieldsOf(p, scene, take);
  Object.assign(k, now);
  if (whole) k.dur_sec = now.file_sec;
  else if (now.file_sec) {
    k.in_sec = Math.max(0, Math.min(k.in_sec, now.file_sec - Math.min(k.dur_sec, now.file_sec)));
    k.dur_sec = Math.min(k.dur_sec, now.file_sec - k.in_sec);
  }
  overwrite(p, k.start_sec, endOf(k), [k.id]);
}

/** Make take number `to` the scene's current one and show it on the timeline: on the video `clipId` when one is meant, else on every video that
 *  plays the current take, else where the scene starts. The rating stays with the take it was given to. -> true when something changed. */
export function pickTake(p, scene, to, clipId = null) {
  const { list, at } = takesOf(p, scene), clip = clipId && clipById(p, clipId), take = list[to], now = (p.scene_renders || {})[scene.id];
  if (!take || !take.media || (at < 0 && now && !clip)) return false;
  if (to === at && (!clip || sameTake(clip, take))) return false;
  keepRating(p, scene);          // the file of the current one may be gone: the others can still be picked
  const shown = clip ? [clip] : (p.video_clips || []).filter((k) => k.scene_id === scene.id && now && sameTake(k, now));
  (p.scene_renders ||= {})[scene.id] = renderFor(take);
  scene.rating = take.rating || ""; scene.rated = take.rated || {};
  if (shown.length) shown.forEach((k) => { if (clipById(p, k.id)) replay(p, k, scene, take); });
  else land(p, scene, take);
  return true;
}

/** The take `dir` steps from the current one. */
export const stepTake = (p, scene, dir, clipId = null) => pickTake(p, scene, takesOf(p, scene, clipId && clipById(p, clipId)).at + dir, clipId);
