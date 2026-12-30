// Bringing files from the media bin onto the timeline: a video on Video 1, a sound as an audio lane.
import { binFile } from "./binvideo.js";
import { clipsOf, endOf, place } from "./clips.js";

/** A video from the bin on Video 1 at `startSec`, over what is there; without it, at the end of the videos. `seconds` is its length when known
 *  (else the project's own length until it is). -> { clip, replaced }, or false. */
export function addVideoClip(p, asset, seconds, startSec = null) {
  if (!asset || asset.kind !== "video") return false;
  const dur = seconds > 0 ? seconds : null, last = clipsOf(p).at(-1);
  return place(p, { media_ref: asset.id, dur_sec: dur ?? (p.num_frames_per_scene || 97) / (p.frame_rate || 25), file_sec: dur }, startSec ?? (last ? endOf(last) : 0));
}

/** A sound from the bin as an audio lane starting at `startSec`. */
export function addAudioTrack(p, asset, startSec, seconds) {
  if (!asset || asset.kind !== "audio") return false;
  const lane = { id: "t" + Math.random().toString(36).slice(2, 10) + Date.now().toString(36), kind: "overlay", media_ref: asset.id, start_sec: Math.max(0, startSec || 0),
    source_in_sec: 0, source_dur: seconds > 0 ? seconds : null, volume: 1, label: asset.name || "Audio" };
  p.audio_tracks = [...(p.audio_tracks || []), lane];
  return lane;
}

/** How long a file of the bin plays, in seconds; the app looks into one this browser cannot read. null when nothing can tell. */
export async function mediaSeconds(app, asset) {
  const own = app && app.dom && app.dom.length ? await app.dom.length(asset.kind, binFile(asset.id)) : null;
  if (own != null) return own;
  try { return (await app.api.mediaSeconds(asset.id)).seconds; } catch { return null; }
}
