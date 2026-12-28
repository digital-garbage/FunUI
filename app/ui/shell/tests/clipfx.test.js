import test from "node:test";
import assert from "node:assert/strict";
import { applyEffect, applyTransition, effectNow, hasNext, tags } from "../clipfx.js";

test("switches toggle, values set, reset clears; unknown ids change nothing", () => {
  const sc = {};
  applyEffect(sc, "flip_h"); applyEffect(sc, "fill_frame"); applyEffect(sc, "blur", 0.3); applyEffect(sc, "crop", 50);
  assert.deepEqual(tags(sc), ["⇄ flip", "fill", "crop 40%", "blur 0.30"]);
  applyEffect(sc, "flip_h"); applyEffect(sc, "fill_frame");
  assert.deepEqual(tags(sc), ["crop 40%", "blur 0.30"]);
  assert.equal(applyEffect(sc, "nope"), false);
  applyEffect(sc, "reset");
  assert.deepEqual(sc.effects, {});
});

test("zoom keeps the ramp settings it already has; a transition names the seam and its frames", () => {
  const sc = { effects: { zoom_ratio: 0.3 } };
  applyEffect(sc, "zoom_in");
  assert.deepEqual([sc.effects.zoom, sc.effects.zoom_ratio, sc.effects.zoom_frames], ["in", 0.3, 25]);
  applyTransition(sc, { id: "x", type: "wipeleft", param: { default: 8 } });
  assert.deepEqual([sc.video_transition, sc.transition_frames, tags(sc).pop()], ["wipeleft", 8, "→ wipeleft"]);
});

test("a zoom is taken off by applying it again, and the other effects stay", () => {
  const sc = {};
  applyEffect(sc, "blur", 0.3); applyEffect(sc, "zoom_in"); applyEffect(sc, "zoom_out");
  assert.deepEqual(tags(sc), ["zoom out", "blur 0.30"]);
  applyEffect(sc, "zoom_out");
  assert.deepEqual(sc.effects, { blur: 0.3 });
});

test("what a clip has now, in the units of the list", () => {
  const sc = {};
  for (const [id, v] of [["blur", 0.4], ["crop", 7], ["fade_in", 1.5]]) applyEffect(sc, id, v);
  for (const id of ["zoom_in", "flip_v", "fill_frame"]) applyEffect(sc, id);
  assert.deepEqual(["blur", "crop", "fade_in", "fade_out", "zoom_in", "zoom_out", "flip_v", "flip_h", "fill_frame", "reverse", "reset"].map((id) => effectNow(sc, id)),
    [0.4, 7, 1.5, null, true, null, true, null, true, null, null]);
  assert.equal(effectNow({}, "blur"), null);
});

test("a transition needs a playing clip after it: on the last one or before a pause, it is not shown", () => {
  const p = { video_clips: [{ id: "a", start_sec: 0, dur_sec: 2, video_transition: "fade" }, { id: "b", start_sec: 2, dur_sec: 2, video_transition: "fade" }, { id: "c", start_sec: 5, dur_sec: 1 }] };
  assert.deepEqual(p.video_clips.map((s) => hasNext(p, s)), [true, false, false]);
  assert.deepEqual([tags(p.video_clips[0], p), tags(p.video_clips[1], p)], [["→ fade"], []]);
});
