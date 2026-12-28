// The videos on Video 1: what plays and what is rendered. Each has its own place in time and belongs to nobody: a video remembers the scene
// that made it (`scene_id`), but the scene can change or go without touching it. Plain functions on the open project, as in edits.js.
//
//   clip: { id, scene_id, start_sec, dur_sec, in_sec (where in its file it starts), media (a render) | media_ref (a file of the media bin),
//           promptId, seed, file_sec (how long its file is), fps, effects, video_transition, transition_frames, audio_volume, excluded }
//
// ONE RULE for the row: what lands on it replaces what it covers, and nothing else moves (`overwrite`). Only a video dropped on the
// divider between two others is put in between them (`insert`).

import { isPicture, planTotal } from "./scenes.js";

const EPS = 0.001;          // less than this apart is the same moment
const LEAST = 0.05;         // a rest shorter than this is no clip, only a flash
const clone = (x) => JSON.parse(JSON.stringify(x));
const newId = () => "v" + Math.random().toString(36).slice(2, 10) + Date.now().toString(36);
const round = (t) => Math.round(t * 1e6) / 1e6;          // sums of lengths would drift apart in the last digits

export const endOf = (k) => k.start_sec + k.dur_sec;
/** The videos in the order they play. */
export const clipsOf = (p) => [...((p && p.video_clips) || [])].sort((a, b) => a.start_sec - b.start_sec);
export const clipById = (p, id) => ((p && p.video_clips) || []).find((k) => k.id === id) || null;
/** The one on screen at `t`: a video owns [start, end), and at the very end of the last one its final frame stays. */
export function clipAt(p, t) {
  const all = clipsOf(p), last = all.at(-1);
  return all.find((k) => t >= k.start_sec - 1e-6 && t < endOf(k) - 1e-6) || (last && t > 0 && Math.abs(endOf(last) - t) < EPS ? last : null);
}
/** The one right after `k` with no pause between, for a transition to blend into. */
export const nextTo = (p, k) => clipsOf(p).find((x) => x.id !== k.id && Math.abs(x.start_sec - endOf(k)) < LEAST) || null;
/** Where the video ends: the last picture or the last separated sound. 0 when nothing plays yet. */
export const cutSeconds = (p) => Math.max(0, ...((p && p.video_clips) || []).map(endOf),
  ...((p && p.audio_tracks) || []).filter((t) => t.kind === "detached").map((t) => (t.start_sec || 0) + (t.source_dur || 0)));

/** How long the timeline is: to the end of the videos, or of the plan while there is none yet. */
export const totalSeconds = (p) => (((p && p.video_clips) || []).length ? cutSeconds(p) : Math.max(cutSeconds(p), p ? planTotal(p) : 0));

/** A video's own sound went with the part that is played no more: the fades and the seam stay with the edge they were made for. */
function headless(k, sec) { k.start_sec = round(k.start_sec + sec); k.in_sec = round(k.in_sec + sec); k.dur_sec = round(k.dur_sec - sec); if (k.effects) { k.effects = { ...k.effects }; delete k.effects.fade_in; } }
function tailless(k, sec) { k.dur_sec = round(k.dur_sec - sec); k.video_transition = ""; k.transition_frames = null; if (k.effects) { k.effects = { ...k.effects }; delete k.effects.fade_out; } }
/** `k` in two at `sec` into it; the second half is put into the project. */
function halve(p, k, sec) {
  const second = { ...clone(k), id: newId() };
  headless(second, sec);
  tailless(k, k.dur_sec - sec);
  p.video_clips.push(second);
  return second;
}

/** Make room from `from` to `to`: whatever plays there goes, the parts outside stay where they are. `keep`: ids that are not touched.
 *  -> what was replaced: [{ clip (as it was), sec }]. */
export function overwrite(p, from, to, keep = []) {
  const hit = [];
  p.video_clips ||= [];
  for (const k of clipsOf(p)) {
    const a = Math.max(from, k.start_sec), b = Math.min(to, endOf(k));
    if (keep.includes(k.id) || b - a <= EPS) continue;
    hit.push({ clip: clone(k), sec: b - a });
    if (from - k.start_sec >= LEAST && endOf(k) - to >= LEAST) halve(p, k, to - k.start_sec);          // it goes on after the new one
    if (from - k.start_sec >= LEAST) tailless(k, endOf(k) - from);
    else if (endOf(k) - to >= LEAST) headless(k, to - k.start_sec);
    else p.video_clips = p.video_clips.filter((x) => x !== k);
  }
  return hit;
}
/** Whether anything plays between `from` and `to`. */
export const occupied = (p, from, to) => ((p && p.video_clips) || []).some((k) => Math.min(to, endOf(k)) - Math.max(from, k.start_sec) > EPS);

/** Put a video on the row at `start`, over whatever is there. -> { clip, replaced } */
export function place(p, fields, start) {
  const clip = { id: newId(), scene_id: null, in_sec: 0, media: null, media_ref: null, promptId: null, seed: null, file_sec: null, fps: null, effects: {}, video_transition: "", transition_frames: null, audio_volume: 1, excluded: false,
    ...fields, start_sec: round(Math.max(0, start)) };
  const replaced = overwrite(p, clip.start_sec, endOf(clip));
  p.video_clips.push(clip);
  return { clip, replaced };
}

/** The divider nearest to `t`, at most `reach` seconds away: where one video ends and the next begins, or where the first one begins when
 *  nothing is before it. `moving`: the ids being dragged; the edges of their own place are no divider. -> its time, or null. */
export function dividerAt(p, t, reach, moving = []) {
  const all = clipsOf(p), out = [];
  all.forEach((k, i) => {
    const before = all[i - 1];
    if (moving.includes(k.id) && (!before || moving.includes(before.id))) return;
    if (before ? Math.abs(k.start_sec - endOf(before)) < LEAST && !moving.includes(before.id) && !moving.includes(k.id) : k.start_sec < LEAST && !moving.includes(k.id)) out.push(k.start_sec);
  });
  const near = out.filter((x) => Math.abs(x - t) <= reach).sort((a, b) => Math.abs(a - t) - Math.abs(b - t))[0];
  return near === undefined ? null : near;
}

/** Move the videos `ids` in between two others, at the divider `at`: those between the old place and the new one slide over to close the one
 *  and open the other, and everything else stays. Several keep their order. */
export function insert(p, ids, at) {
  const moved = clipsOf(p).filter((k) => ids.includes(k.id)), was = JSON.stringify(p.video_clips);
  let seam = at;
  for (const k of moved) {
    const others = p.video_clips.filter((x) => x !== k), d = k.dur_sec;
    if (endOf(k) <= seam + EPS) {
      others.forEach((x) => { if (x.start_sec >= endOf(k) - LEAST && x.start_sec > k.start_sec && endOf(x) <= seam + EPS) x.start_sec = round(x.start_sec - d); });
      k.start_sec = round(seam - d);
    } else {
      others.forEach((x) => { if (x.start_sec >= seam - EPS && x.start_sec < k.start_sec) x.start_sec = round(x.start_sec + d); });
      k.start_sec = round(seam);
      seam += d;
    }
  }
  moved.forEach(unblend);
  return JSON.stringify(p.video_clips) !== was;
}
/** A seam was made for the video that came after it: with another one there it is a plain cut. */
const unblend = (k) => { k.video_transition = ""; k.transition_frames = null; };

/** Make room for `sec` seconds at the divider `at`: the videos after it move on, only as far as the pauses between them do not take it up. */
export function makeRoom(p, at, sec) {
  let end = at + sec;
  for (const k of clipsOf(p)) {
    if (k.start_sec < at - EPS || k.start_sec >= end - EPS) continue;
    k.start_sec = round(end);
    end = endOf(k);
  }
}

/** Slide the videos `ids` by `delta` seconds, together, and drop them over whatever is there. */
export function move(p, ids, delta) {
  const moved = clipsOf(p).filter((k) => ids.includes(k.id));
  const d = moved.length ? Math.max(delta, -moved[0].start_sec) : 0;       // the first one stops at zero, the others keep their distance
  if (Math.abs(d) < EPS) return false;
  moved.forEach((k) => { k.start_sec = round(k.start_sec + d); });
  moved.forEach((k) => overwrite(p, k.start_sec, endOf(k), ids));
  return true;
}

/** Trade places with the video before (-1) or after (1): the two together keep their place, and so does the pause between them. */
export function swapPlaces(p, id, dir) {
  const all = clipsOf(p), at = all.findIndex((k) => k.id === id), a = all[Math.min(at, at + dir)], b = all[Math.max(at, at + dir)];
  if (at < 0 || !a || !b) return false;
  const start = a.start_sec, end = endOf(b);
  b.start_sec = start;
  a.start_sec = round(end - a.dur_sec);
  unblend(a); unblend(b);
  return true;
}

const frame = (p) => 1 / (p.frame_rate || 25);

/** How far the edges of a video can be pulled out, in seconds: as far as its file goes and the videos beside it leave room. -> [start, end] */
export function roomOf(p, k) {
  const others = (p.video_clips || []).filter((x) => x !== k);
  const left = Math.max(0, ...others.filter((x) => endOf(x) <= k.start_sec + EPS).map(endOf)), right = Math.min(Infinity, ...others.filter((x) => x.start_sec >= endOf(k) - EPS).map((x) => x.start_sec));
  const file = k.media && isPicture(k.media.filename) ? Infinity : (k.file_sec ?? k.in_sec + k.dur_sec) - k.in_sec - k.dur_sec;          // a picture lasts as long as it is wanted
  return [Math.max(0, Math.min(k.in_sec, k.start_sec - left)), Math.max(0, Math.min(file, right - endOf(k)))];
}

/** Pull an edge by `delta` seconds, in whole frames: "in" or "out". It can be pulled out again as far as the file goes, and stops at the next video. */
export function trim(p, id, edge, delta) {
  const k = clipById(p, id);
  if (!k) return false;
  const one = frame(p), least = Math.max(one, LEAST);
  const d = Math.round(delta / one) * one, [left, right] = roomOf(p, k);
  if (edge === "in") {
    const cut = Math.min(Math.max(d, -left), k.dur_sec - least);
    if (Math.abs(cut) < EPS) return false;
    Object.assign(k, { start_sec: round(k.start_sec + cut), in_sec: round(k.in_sec + cut), dur_sec: round(k.dur_sec - cut) });
    return true;
  }
  const next = Math.max(least, k.dur_sec + Math.min(d, right));
  if (Math.abs(next - k.dur_sec) < EPS) return false;
  k.dur_sec = round(next);
  return true;
}

/** Slide what plays within the video without changing its place or length. */
export function slip(p, id, delta) {
  const k = clipById(p, id);
  if (!k || !delta) return false;
  const most = k.file_sec != null ? Math.max(0, k.file_sec - k.dur_sec) : Infinity, next = round(Math.max(0, Math.min(k.in_sec + delta, most)));
  if (next === k.in_sec) return false;
  k.in_sec = next;
  return true;
}

/** Cut a video in two at `at` seconds on the timeline. -> the second half, or false. */
export function split(p, id, at) {
  const k = clipById(p, id);
  if (!k) return false;
  const one = frame(p), cut = Math.round((at - k.start_sec) / one) * one;
  if (cut < LEAST || k.dur_sec - cut < LEAST) return false;
  return halve(p, k, cut);
}

/** Take videos off the row. The others stay where they are. */
export function removeClips(p, ids) {
  const left = (p.video_clips || []).filter((k) => !ids.includes(k.id));
  if (left.length === (p.video_clips || []).length) return false;
  p.video_clips = left;
  return true;
}
