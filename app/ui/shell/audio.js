// Audio lanes. A video's own sound can be pulled onto a lane of its own: the lane plays the sound independently, and the video goes quiet.
import { clipById, clipsOf } from "./clips.js";

const newId = () => "t" + Math.random().toString(36).slice(2, 10) + Date.now().toString(36);

/** Does this video have sound to pull out. */
export const hasEmbeddedAudio = (k) => Boolean(k && !k.excluded && k.audio_volume !== 0 && (k.media_ref || k.media));

const sourceOf = (k) => (k.media_ref ? { media_id: k.media_ref } : k.media);

/** Resolve a video's current source and save its audio before any timeline edit. */
export async function prepareAudio(p, clipId, api) {
  const k = clipById(p, clipId);
  if (!hasEmbeddedAudio(k)) return null;
  const source = sourceOf(k);
  const { media } = await api.extractAudio(source);
  return { mediaId: media?.id || null, source };
}

/** Pull a video's sound onto its own lane. -> the lane, or false (nothing to pull, or already pulled). */
export function separate(p, clipId, prepared) {
  const k = clipById(p, clipId);
  if (!hasEmbeddedAudio(k)) return false;
  if (prepared && (!prepared.mediaId || JSON.stringify(sourceOf(k)) !== JSON.stringify(prepared.source))) return false;
  const lane = { id: newId(), kind: "detached", start_sec: k.start_sec, source_in_sec: k.in_sec, source_dur: k.dur_sec, source_end_sec: k.in_sec + k.dur_sec,
    pinned_media: prepared || k.media_ref ? null : JSON.parse(JSON.stringify(k.media)),
    pinned_bin_ref: prepared?.mediaId || k.media_ref || null,
    volume: k.audio_volume != null ? k.audio_volume : 1, label: `Video ${clipsOf(p).findIndex((x) => x.id === clipId) + 1} audio` };
  p.audio_tracks = [...(p.audio_tracks || []), lane];
  k.audio_volume = 0;
  return lane;
}

/** Remove a track. Removing a video's separated audio leaves the video silent. */
export function removeTrack(p, id) {
  const left = (p.audio_tracks || []).filter((x) => x.id !== id);
  if (left.length === (p.audio_tracks || []).length) return false;
  p.audio_tracks = left;
  return true;
}

/** Two pieces of one split sound on the same spot would hide each other on the timeline: the one that was changed gets a lane of its own. */
export function settle(p, t) {
  if (!t.lane_id) return;
  const len = (x) => x.source_dur ?? 1, from = t.start_sec || 0, to = from + len(t);
  if ((p.audio_tracks || []).some((x) => x !== t && (x.lane_id || x.id) === t.lane_id && (x.start_sec || 0) < to - 0.001 && (x.start_sec || 0) + len(x) > from + 0.001)) t.lane_id = newId();
}

/** Slide a sound along the timeline. */
export function moveLane(p, id, deltaSec) {
  const t = (p.audio_tracks || []).find((x) => x.id === id);
  if (!t || !deltaSec) return false;
  const was = t.start_sec || 0;
  t.start_sec = Math.max(0, was + deltaSec);
  settle(p, t);
  return t.start_sec !== was;
}

/** Trim a sound. "in" cuts the head off (positive) or gives it back (negative, never before the sound begins);
 *  "out" sets the tail (never past the sound's own length). */
export function trimLane(p, id, edge, deltaSec) {
  const t = (p.audio_tracks || []).find((x) => x.id === id);
  if (!t || !deltaSec || t.source_dur == null) return false;
  const dur = t.source_dur, inAt = t.source_in_sec || 0;
  if (edge === "out") {
    t.source_dur = Math.max(0.1, Math.min(dur + deltaSec, (t.source_end_sec ?? Infinity) - inAt));
    settle(p, t);
    return t.source_dur !== dur;
  }
  const d = Math.min(Math.max(deltaSec, -inAt, -(t.start_sec || 0)), dur - 0.1);
  if (!d) return false;
  t.source_in_sec = inAt + d; t.source_dur = dur - d; t.start_sec = (t.start_sec || 0) + d;
  settle(p, t);
  return true;
}

/** Cut a file lane in two at `atSec` (timeline seconds); both halves keep playing what they did. -> the new (later) lane, or false. */
export function splitTrack(p, id, atSec) {
  const t = (p.audio_tracks || []).find((x) => x.id === id);
  if (!t || t.source_dur == null) return false;
  const start = t.start_sec || 0, cut = atSec - start;
  if (!(cut > 0.05 && cut < t.source_dur - 0.05)) return false;
  const laneId = t.lane_id || t.id;
  const tail = { ...t, id: newId(), lane_id: laneId, start_sec: atSec, source_in_sec: (t.source_in_sec || 0) + cut, source_dur: t.source_dur - cut };
  t.lane_id = laneId;
  t.source_dur = cut;
  delete tail.fade_in_sec; delete t.fade_out_sec;       // the sound still fades once: in at its start, out at its end
  p.audio_tracks = [...p.audio_tracks, tail];
  return tail;
}
