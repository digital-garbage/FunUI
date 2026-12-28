import test from "node:test";
import assert from "node:assert/strict";
import { clipSpecs } from "./clips.js";

const clip = (id, start_sec, dur_sec, more = {}) => ({ id, start_sec, dur_sec, in_sec: 0, media: { filename: `${id}.mp4`, subfolder: "", type: "output" }, effects: {}, ...more });
const p = { frame_rate: 25, scenes: [{ id: "s" }], video_clips: [clip("v", 14, 2, { media: null, media_ref: "m1", in_sec: 1 }), clip("a", 0, 4, { in_sec: 0.5 }), clip("c", 4, 4, { excluded: true }), clip("d", 8, 4.5)] };

test("every video goes to the render in the order it plays, with its place and the pause after it; a left out one does not", () => {
  const specs = clipSpecs(p);
  assert.deepEqual(specs.map((x) => [x.clip_id, x.clip_no, x.at, x.dur, x.in, x.gap_after]), [["a", 1, 0, 4, 0.5, 0], ["d", 3, 8, 4.5, 0, 1.5], ["v", 4, 14, 2, 1, 0]]);
  assert.deepEqual([specs[0].filename, specs[2].bin_media_ref, specs[2].filename], ["a.mp4", "m1", undefined]);
  assert.deepEqual([clipSpecs({}), clipSpecs({ video_clips: [] })], [[], []]);
});

test("black before the first video is told, but not for a pick by hand", () => {
  const q = { video_clips: [clip("a", 2.5, 1)] };
  assert.equal(clipSpecs(q)[0].lead, 2.5);
  assert.equal("lead" in clipSpecs(q, new Set(["a"]))[0], false);
  assert.equal("lead" in clipSpecs(p)[0], false);
});

test("only the picked videos are kept, still in order, also one that is left out of the full render", () => {
  assert.deepEqual(clipSpecs(p, new Set(["v", "a"])).map((x) => x.clip_id), ["a", "v"]);
  assert.deepEqual(clipSpecs(p, new Set(["c"])).map((x) => x.clip_id), ["c"]);
});

test("a video's volume, effects and seam reach the render (frames become seconds at the clip's rate)", () => {
  const q = { frame_rate: 25, video_clips: [clip("a", 0, 2, { audio_volume: 0, effects: { flip_h: true }, video_transition: "crossfade", transition_frames: 10 }), clip("b", 2, 2, { audio_volume: 0.4 }), clip("c", 4, 2)] };
  const [a, b, last] = clipSpecs(q);
  assert.deepEqual([a.volume, b.volume, last.volume], [0, 0.4, 1]);
  assert.deepEqual([a.fx, a.transition, a.tdur], [{ flip_h: true }, "crossfade", 0.4]);
  assert.deepEqual([b.fx, b.transition, b.tdur], [{}, "", 0]);
});

test("the last clip says how long the left out ones behind it are; a pick by hand does not", () => {
  const q = { video_clips: [clip("a", 0, 2), clip("b", 2.5, 2, { excluded: true })] };
  assert.equal(clipSpecs(q).at(-1).left_after, 2);
  assert.equal("left_after" in clipSpecs(q, new Set(["a"]))[0], false);
  q.video_clips[1].excluded = false;
  assert.equal(clipSpecs(q).at(-1).left_after, 0);
});
