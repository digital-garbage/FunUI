import test from "node:test";
import assert from "node:assert/strict";
import { firstScene } from "../../shell/scenes.js";
import { pickedRenders } from "../../shell/renders.js";

const video = { id: "v", source: { type: "video" } };
const project = { scenes: [video, { id: "a" }, { id: "b" }],
  scene_renders: { a: { media: { filename: "a.mp4" } }, b: { media: { filename: "b.mp4" } } } };

test("Scene 1 is the first scene the model makes", () => {
  assert.equal(firstScene(project).id, "a");
  assert.equal(firstScene({ scenes: [] }), null);
});

test("a clip tool works on Scene 1 while nothing is picked, whatever the inspector shows", () => {
  assert.deepEqual(pickedRenders(project, { ids: [], focus: "b" }).map((m) => m.filename), ["a.mp4"]);
  assert.deepEqual(pickedRenders(project, { ids: ["b"], focus: "b" }).map((m) => m.filename), ["b.mp4"]);
});
