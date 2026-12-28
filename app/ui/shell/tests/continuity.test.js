import test from "node:test";
import assert from "node:assert/strict";
import { previousClip } from "../continuity.js";

const media = { filename: "a.mp4", subfolder: "", type: "output" };
const p = (...video_clips) => ({ scenes: [{ id: "a" }, { id: "b" }, { id: "c", excluded: true }, { id: "d" }, { id: "e" }], scene_renders: { a: { media, durationSec: 4 } }, video_clips });
const piece = (more) => ({ id: "v", scene_id: "a", media, start_sec: 0, dur_sec: 4, in_sec: 0, effects: {}, ...more });

test("a shot continues from the scene right before it, if that one has a video", () => {
  const q = p();
  assert.deepEqual(previousClip(q, q.scenes[1]), { sceneId: "a", render: { media, inSec: 0 }, dur: 4, reverse: false });
  assert.match(previousClip(q, q.scenes[3]).why, /left out/);
  assert.match(previousClip(q, q.scenes[4]).why, /no video yet/);
  assert.deepEqual([previousClip(q, q.scenes[0]).why, previousClip(q, q.scenes[0]).quiet], ["it is the first scene", true]);
});

test("it continues from where the video was cut on Video 1, wherever that was moved to; a piece of another take does not count", () => {
  const q = p(piece({ id: "v1", start_sec: 9, dur_sec: 1, in_sec: 2 }), piece({ id: "v2", start_sec: 2, dur_sec: 1 }), piece({ id: "v3", start_sec: 20, media: { ...media, filename: "old.mp4" } }));
  const got = previousClip(q, q.scenes[1]);
  assert.deepEqual([got.render.inSec, got.dur], [2, 1]);
  assert.equal(previousClip(p(piece({ effects: { reverse: true } })), { id: "b" }).reverse, true);
});
