import test from "node:test";
import assert from "node:assert/strict";
import { outline, waves } from "./wave.js";
import { videoLane } from "./lanes.js";
import { tracksLanes } from "../audio/tracks.js";

const sound = { rate: 10, peaks: Array.from({ length: 40 }, (_, i) => (i < 20 ? 255 : 51)) };

test("a clip shows the part of its file that it plays, turned round when it plays backwards and as loud as it is set", () => {
  assert.deepEqual(outline(sound, { from: 1.9, dur: 0.2 }), [1, 0.2]);
  assert.deepEqual(outline(sound, { from: 1.9, dur: 0.2, reverse: true }), [0.2, 1]);
  assert.deepEqual(outline(sound, { from: 1.9, dur: 0.2, gain: () => 0.5 }), [0.5, 0.1]);
  assert.deepEqual(outline(sound, { from: 3.9, dur: 0.3 }), [0.2, 0, 0], "past the file's end there is silence");
  assert.equal(outline(sound, { from: 0, dur: 900 }).length, 600);
});

test("a file is asked about once and the timeline is drawn again when the answer comes", async () => {
  const asked = [];
  let again = 0;
  const wave = waves(async (q) => { asked.push(q); return sound; }, () => { again += 1; });
  const spec = { query: { bin: "x" }, from: 0, dur: 0.1 };
  assert.deepEqual([wave(spec), wave(spec), wave(undefined)], [undefined, undefined, undefined]);
  await new Promise((r) => setTimeout(r, 0));
  assert.deepEqual([wave(spec), asked, again], [[1], ["bin=x"], 1]);
});

test("a clip has its sound on the video track until the sound is moved away or removed; a track has its own", () => {
  const clip = (more) => ({ id: "v", media_ref: "m", start_sec: 0, dur_sec: 3, in_sec: 0, ...more });
  const soundOf = (more) => videoLane({ frame_rate: 25, video_clips: [clip(more)] }, [], null).clips[0].sound;
  assert.deepEqual([soundOf({}).query, soundOf({ in_sec: 1 }).from], [{ bin: "m" }, 1]);
  assert.deepEqual([soundOf({ audio_volume: 0 }), soundOf({ media_ref: null, media: { filename: "a.png" } })], [undefined, undefined]);
  assert.deepEqual(tracksLanes({ scenes: [] }), [], "no empty track is drawn");
  const [lane] = tracksLanes({ video_clips: [clip({})], frame_rate: 25, audio_tracks: [{ id: "t", media_ref: "a", start_sec: 0, source_dur: 10, fade_out_sec: 1 }] });
  assert.deepEqual([lane.clips[0].sound.query, lane.clips[0].sound.gain(2.5)], [{ bin: "a" }, 0.5], "it fades out where the video ends");
});

test("a clip whose file left the bin says so and shows nothing of it", async () => {
  const { learn } = await import("../../shell/bin.js");
  learn([{ id: "kept", name: "kept.mp4", kind: "video" }]);
  const [clip] = videoLane({ frame_rate: 25, video_clips: [{ id: "v", media_ref: "gone", start_sec: 0, dur_sec: 3, in_sec: 0 }] }, [], null).clips;
  assert.deepEqual([clip.title, clip.thumbs, clip.sound], ["(file deleted from the bin)", undefined, undefined]);
});
