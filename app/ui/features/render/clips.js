// The cut as the render route wants it: one spec per video of Video 1, in the order they play. Pure.
import { clipsOf, endOf } from "../../shell/clips.js";

/** `only`: a Set of clip ids to keep (the picked ones; one picked by hand is wanted even if left out of the full render). A video that is left out
 *  closes up: the pauses around it stay, its own time does not. */
export function clipSpecs(p, only) {
  const all = clipsOf(p), specs = [];
  all.forEach((k, i) => {
    if (only ? !only.has(k.id) : k.excluded) return;
    const next = all[i + 1], fps = k.fps || p.frame_rate || 25;
    specs.push({ clip_id: k.id, clip_no: i + 1, at: k.start_sec, dur: k.dur_sec, fps, gap_after: next ? Math.max(0, next.start_sec - endOf(k)) : 0, fx: k.effects || {}, transition: k.video_transition || "",
      tdur: k.transition_frames > 0 ? k.transition_frames / fps : 0, volume: k.audio_volume != null ? k.audio_volume : 1, in: k.in_sec, ...(k.media_ref ? { bin_media_ref: k.media_ref } : k.media) });
  });
  if (specs.length && !only) {
    if (all[0].start_sec > 0.001) specs[0].lead = all[0].start_sec;                 // nothing plays before the first video
    const last = specs.at(-1), end = endOf(all.at(-1));
    last.left_after = Math.max(0, end - last.at - last.dur - last.gap_after);       // left out videos behind the last one
  }
  return specs;
}
