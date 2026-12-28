import test from "node:test";
import assert from "node:assert/strict";
import { LTX_GRID, anchorOf, clock, plan, planSeconds, planTotal, sceneNo, snapFrames, startOf } from "../scenes.js";

const P = { num_frames_per_scene: 97, frame_rate: 25, scenes: [{ id: "a" }, { id: "b" }, { id: "c" }], scene_renders: {} };

test("a scene follows the project's length until it has one of its own", () => {
  assert.equal(planSeconds(P.scenes[0], P), 97 / 25);
  assert.equal(planSeconds({ id: "x", frames_mode: "custom", frames: 49 }, P), 49 / 25);
});

test("the plan uses the rate the model really played a video at, its own video first", () => {
  const p = { ...P, scene_renders: { a: { durationSec: 5, frames: 100, fps: 25 }, b: { durationSec: 2, frames: 100, fps: 25 } } };
  assert.deepEqual(p.scenes.map((s) => planSeconds(s, p)), [4.85, 1.94, 4.85]);
  assert.equal(planSeconds({ id: "x", fps_mode: "custom", fps: 50 }, p), 97 / 50, "asked for at another rate says nothing");
  assert.equal(planSeconds(P.scenes[0], { ...P, scene_renders: { a: { durationSec: 5 } } }), 97 / 25, "a video of unknown frames says nothing");
});

test("frames snap onto the model's grid, never below one step", () => {
  assert.equal(snapFrames(100), 97);
  assert.equal(snapFrames(100, "ceil"), 105);
  assert.equal(snapFrames(1), 9);
  assert.equal(snapFrames(40, "round", { step: 17, base: 5 }), 39);
  assert.deepEqual(LTX_GRID, { step: 8, base: 1, fps: null });
});

test("the Scenes row lays every scene end to end in the plan's order, a left-out one in its place", () => {
  const p = { ...P, scenes: [{ id: "a" }, { id: "b", excluded: true }, { id: "c", frames_mode: "custom", frames: 25 }] };
  assert.deepEqual(plan(p).map((s) => [s.id, s.start, s.dur]), [["a", 0, 3.88], ["b", 3.88, 3.88], ["c", 7.76, 1]]);
  assert.deepEqual([startOf(p, "c"), startOf(p, "gone"), planTotal(p), sceneNo(p, "c"), sceneNo(p, "gone")], [7.76, 0, 8.76, 3, 0]);
  assert.deepEqual([plan({}), planTotal({})], [[], 0]);
  assert.equal(clock(125), "02:05");
});

test("a scene's own prefix replaces the project's anchor, even an empty one", () => {
  const p = { anchor: "film still" };
  assert.equal(anchorOf({ id: "a" }, p), "film still");
  assert.equal(anchorOf({ id: "a", anchor: null }, p), "film still");
  assert.equal(anchorOf({ id: "a", anchor: "" }, p), "");
  assert.equal(anchorOf({ id: "a", anchor: "warm" }, p), "warm");
  assert.equal(anchorOf(null, p), "film still");
});
