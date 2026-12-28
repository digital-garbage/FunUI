import test from "node:test";
import assert from "node:assert/strict";
import { firstScene } from "../../shell/scenes.js";
import { pickedRenders } from "../../shell/renders.js";

const project = { scenes: [{ id: "a" }, { id: "b" }],
  scene_renders: { a: { media: { filename: "a.mp4" } }, b: { media: { filename: "b.mp4" } } } };

test("Scene 1 is the first scene of the plan", () => {
  assert.equal(firstScene(project).id, "a");
  assert.equal(firstScene({ scenes: [] }), null);
});

test("a clip tool works on Scene 1 while nothing is picked, whatever the inspector shows", () => {
  assert.deepEqual(pickedRenders(project, { ids: [], clips: [], focus: "b" }).map((m) => m.filename), ["a.mp4"]);
  assert.deepEqual(pickedRenders(project, { ids: ["b"], clips: [], focus: "b" }).map((m) => m.filename), ["b.mp4"]);
  const p = { ...project, video_clips: [{ id: "k", scene_id: "a", media: { filename: "older.mp4" } }] };
  assert.deepEqual(pickedRenders(p, { ids: [], clips: ["k"], focus: "a" }).map((m) => m.filename), ["older.mp4"], "a picked video is meant by itself, whatever its scene has now");
});
