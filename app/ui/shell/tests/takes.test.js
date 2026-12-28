import test from "node:test";
import assert from "node:assert/strict";
import { land, landingOf, pickTake, stepTake, takeOfClip, takesOf } from "../takes.js";

const file = (n) => ({ filename: `${n}.mp4` });
const clip = (id, n, start_sec, dur_sec, more = {}) => ({ id, scene_id: "a", media: file(n), promptId: `p${n}`, start_sec, dur_sec, in_sec: 0, file_sec: dur_sec, effects: {}, ...more });
/** A scene with three takes; its current one, the third, plays on Video 1. */
const proj = () => ({
  num_frames_per_scene: 100, frame_rate: 25,
  scenes: [{ id: "a", rating: "10", rated: { text: "now", at: 2 } }, { id: "b" }],
  scene_renders: { a: { media: file(3), promptId: "p3" } },
  scene_variants: { a: [{ media: file(1), promptId: "p1", secs: 4, rating: "1", rated: { text: "then", at: 1 } }, { media: file(2), promptId: "p2", secs: 4, rating: "" }, { media: file(3), promptId: "p3", secs: 4, rating: "" }] },
  video_clips: [clip("v", 3, 0, 4)],
});
const row = (p) => [...p.video_clips].sort((x, y) => x.start_sec - y.start_sec).map((k) => [k.media.filename, k.start_sec, k.dur_sec, k.in_sec]);

test("the current take, or the one a video plays, is found among the scene's takes", () => {
  const p = proj();
  assert.equal(takesOf(p, p.scenes[0]).at, 2);
  assert.equal(takesOf(p, p.scenes[0], clip("x", 1, 0, 1)).at, 0);
  assert.equal(takesOf(p, p.scenes[1]).at, -1);
});

test("stepping puts another take on the video that shows the current one, and carries the ratings", () => {
  const p = proj();
  assert.equal(stepTake(p, p.scenes[0], -3), false);                  // before the first take
  assert.equal(stepTake(p, p.scenes[0], -1), true);
  assert.deepEqual([p.scene_renders.a.media.filename, p.video_clips[0].media.filename, p.video_clips[0].promptId], ["2.mp4", "2.mp4", "p2"]);
  assert.deepEqual([p.scene_variants.a[2].rating, p.scene_variants.a[2].rated], ["10", { text: "now", at: 2 }], "the take that left keeps what it was rated");
  assert.equal(stepTake(p, p.scenes[0], -1), true);
  assert.equal(p.scenes[0].rating, "1", "the take that arrived brings its rating");
  assert.equal(stepTake(p, p.scenes[0], -1), false, "nothing before the first");
});

test("a cut piece keeps its place and its length when another take is put on it; a whole video takes the take's length", () => {
  const p = proj();
  p.scene_variants.a[1].secs = 6;
  p.video_clips = [clip("v", 3, 10, 1, { in_sec: 2, file_sec: 4 })];
  stepTake(p, p.scenes[0], -1);
  assert.deepEqual(row(p), [["2.mp4", 10, 1, 2]]);
  const q = proj();
  q.scene_variants.a[1].secs = 6;
  q.video_clips.push(clip("w", 9, 4, 4, { scene_id: "b" }));
  stepTake(q, q.scenes[0], -1);
  assert.deepEqual(row(q), [["2.mp4", 0, 6, 0], ["9.mp4", 6, 2, 2]], "a longer one goes over the start of the next video");
  const short = proj();
  short.scene_variants.a[1].secs = 1;
  short.video_clips = [clip("v", 3, 10, 2, { in_sec: 2, file_sec: 4 })];
  stepTake(short, short.scenes[0], -1);
  assert.deepEqual(row(short), [["2.mp4", 10, 1, 0]], "never past the end of its file");
});

test("a take picked for one video leaves the scene's other videos alone", () => {
  const p = proj();
  p.video_clips.push(clip("w", 3, 8, 4));
  assert.equal(stepTake(p, p.scenes[0], -1, "w"), true);
  assert.deepEqual(row(p).map((x) => x[0]), ["3.mp4", "2.mp4"]);
});

test("a take picked while the scene has no video on Video 1 lands where the scene starts", () => {
  const p = proj();
  p.scenes.reverse(); p.video_clips = [];
  assert.equal(stepTake(p, p.scenes[1], -1), true);
  assert.deepEqual(row(p), [["2.mp4", 4, 4, 0]]);
});

test("a finished video lands where its scene starts, over what is there", () => {
  const p = proj(), take = { media: file(5), promptId: "p5", secs: 3, seed: 7 };
  assert.deepEqual(landingOf(p, p.scenes[1], take), { start: 4, dur: 3 });
  const { clip: made, replaced } = land(p, p.scenes[0], take);
  assert.deepEqual([made.scene_id, made.promptId, made.seed, made.file_sec, replaced.length], ["a", "p5", 7, 3, 1]);
  assert.deepEqual(row(p), [["5.mp4", 0, 3, 0], ["3.mp4", 3, 1, 3]]);
  assert.equal(landingOf(p, p.scenes[1], { media: file(6) }).dur, 4, "a video of unknown length is as long as its scene");
});

test("a clip whose render is not one of its takes cannot be stepped", () => {
  const p = proj();
  p.scene_renders.a = { media: file(9), promptId: "other" };
  assert.equal(stepTake(p, p.scenes[0], 1), false);
});

test("any take can be picked by its number; the one already showing and numbers out of range do nothing", () => {
  const p = proj();
  assert.equal(pickTake(p, p.scenes[0], 2), false);
  assert.equal(pickTake(p, p.scenes[0], 9), false);
  assert.equal(pickTake(p, p.scenes[0], 0), true);
  assert.equal(p.scene_renders.a.media.filename, "1.mp4");
  assert.deepEqual([p.scenes[0].rating, p.scenes[0].rated], ["1", { text: "then", at: 1 }]);
});

test("a video's rating is written where its take keeps it: on the scene for the current one, else on the take, also when the scene is gone", () => {
  const p = proj(), old = clip("o", 1, 9, 1, { in_sec: 2 });
  assert.equal(takeOfClip(p, p.video_clips[0]).holder, p.scenes[0]);
  const got = takeOfClip(p, old);
  assert.deepEqual([got.holder === p.scene_variants.a[0], got.scene.id, got.render.inSec], [true, "a", 2]);
  p.scenes.shift();
  assert.deepEqual([takeOfClip(p, old).scene, takeOfClip(p, old).holder.rating], [null, "1"]);
  assert.deepEqual([takeOfClip(p, null), takeOfClip(p, { id: "b", media_ref: "m" })], [null, null]);
});

test("a take from before runs had ids is found by its file, not taken for the one it replaced", () => {
  const take = (n, promptId) => ({ media: file(n), ...(promptId ? { promptId } : {}), rating: "" });
  const p = { scenes: [{ id: "s" }], scene_renders: { s: { media: file("B"), promptId: "pB" } }, scene_variants: { s: [take("A"), take("B", "pB")] } };
  assert.equal(stepTake(p, p.scenes[0], -1), true);
  assert.equal(takesOf(p, p.scenes[0]).at, 0);
  p.scenes[0].rating = "liked";
  assert.equal(stepTake(p, p.scenes[0], 1), true);
  assert.deepEqual(p.scene_variants.s.map((t) => t.rating), ["liked", ""]);
});

test("a video listed twice counts once, so every take after it can be reached", () => {
  const p = proj(), first = p.scene_variants.a[0];
  p.scene_variants.a.push({ ...first, rating: "" }, { ...first, rating: "" }, { media: file(4), promptId: "p4", rating: "" });
  assert.equal(takesOf(p, p.scenes[0]).list.length, 4);
  assert.equal(stepTake(p, p.scenes[0], 1), true);
  assert.equal(p.scene_renders.a.media.filename, "4.mp4");
  assert.equal(takesOf(p, p.scenes[0]).at, 3);
});
