import test from "node:test";
import assert from "node:assert/strict";
import { addVideoClip, addAudioTrack } from "../imports.js";

test("a bin video becomes a clip as long as the file; one of unknown length follows the project until it is probed", () => {
  const p = { scenes: [], num_frames_per_scene: 50, frame_rate: 25 };
  const known = addVideoClip(p, { id: "m1", kind: "video" }, 4);
  assert.deepEqual([known.clip.media_ref, known.clip.start_sec, known.clip.dur_sec, known.clip.file_sec], ["m1", 0, 4, 4]);
  const unknown = addVideoClip(p, { id: "m2", kind: "video" }, 0);
  assert.deepEqual([unknown.clip.start_sec, unknown.clip.dur_sec, unknown.clip.file_sec], [4, 2, null], "after the last one");
  const over = addVideoClip(p, { id: "m3", kind: "video" }, 1, 2);
  assert.deepEqual([over.clip.start_sec, over.replaced.map((x) => x.sec)], [2, [1]], "where it is dropped it replaces what it covers");
  assert.equal(addVideoClip(p, { id: "i", kind: "image" }), false);
  assert.equal(p.video_clips.length, 4);
});

test("a bin sound becomes a lane from the playhead; only audio is accepted", () => {
  const p = {};
  const t = addAudioTrack(p, { id: "a", kind: "audio", name: "tone" }, -3, 2);
  assert.deepEqual([t.start_sec, t.source_dur, t.label, p.audio_tracks.length], [0, 2, "tone", 1]);
  assert.equal(addAudioTrack(p, { id: "v", kind: "video" }, 0), false);
});
