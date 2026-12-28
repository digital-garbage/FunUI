import test from "node:test";
import assert from "node:assert/strict";
import { createSelection, pickedScenes, shownScene, shownVideo, workScene } from "../selection.js";

const order = ["a", "b", "c", "d"];
/** Four scenes; scene b made the videos v1 and v2, v3 is a file of the media bin. */
function app() {
  let focus = "a";
  const project = { project: { id: "p", scenes: order.map((id) => ({ id })), video_clips: [{ id: "v1", scene_id: "b" }, { id: "v2", scene_id: "b" }, { id: "v3", scene_id: null }] },
    get scenes() { return this.project ? this.project.scenes : []; }, get selectedId() { return focus; }, select(id) { focus = id; } };
  return { project, selection: createSelection({ project }) };
}

test("a click picks one; cmd toggles; shift extends from where you started, on either row", () => {
  const { selection: sel } = app();
  for (const [pick, ids, have] of [[(...a) => sel.pick(...a), order, () => sel.ids], [(...a) => sel.pickClip(...a), ["v1", "v2", "v3"], () => sel.clips]]) {
    pick(ids[1], {}, ids);
    assert.deepEqual(have(), [ids[1]]);
    pick(ids[2], { additive: true }, ids);
    assert.deepEqual(have(), [ids[1], ids[2]]);
    pick(ids[2], { additive: true }, ids);
    assert.deepEqual(have(), [ids[1]]);
    pick(ids[0], { range: true }, ids);
    assert.deepEqual(have(), [ids[0], ids[1]]);
  }
});

test("scenes and videos are never picked together, and a video brings its scene into focus", () => {
  const a = app(), { selection: sel, project } = a;
  sel.pick("d");
  sel.pickClip("v2");
  assert.deepEqual([sel.ids, sel.clips, sel.clip, project.selectedId], [[], ["v2"], "v2", "b"]);
  assert.deepEqual([shownVideo(a).id, shownScene(a).id, workScene(a).id, pickedScenes(a).map((s) => s.id)], ["v2", "b", "b", ["b"]]);
  sel.pickClip("v3");
  assert.deepEqual([shownVideo(a).id, shownScene(a), workScene(a), pickedScenes(a)], ["v3", null, null, []], "a file of the bin has no scene to work on");
  sel.pick("c");
  assert.deepEqual([sel.clips, sel.clip, shownVideo(a), shownScene(a).id], [[], null, null, "c"]);
});

test("what is gone drops out of the selection", () => {
  const { selection: sel, project } = app();
  sel.pick("c");
  project.project.scenes = project.scenes.filter((s) => s.id !== "c");
  assert.deepEqual(sel.ids, []);
  sel.pickClip("v1");
  project.project.video_clips.shift();
  assert.deepEqual([sel.clips, sel.clip], [[], null]);
  sel.pickClip("v2");
  project.project = { ...project.project, id: "another" };
  assert.deepEqual(sel.clips, [], "another project");
});

test("nothing is selected until it is picked, and clear leaves the inspector focus without selecting it again", () => {
  const a = app(), { selection: sel } = a;
  assert.deepEqual([sel.ids, sel.clips, workScene(a).id], [[], [], "a"]);
  sel.clear();
  assert.deepEqual([sel.ids, sel.focus], [[], "a"]);
  sel.pick("b");
  sel.pick("b", { additive: true });
  assert.deepEqual(sel.ids, []);
  a.project.project = null;
  assert.deepEqual([sel.clips, shownVideo(a), shownScene(a), workScene(a), pickedScenes(a)], [[], null, null, null, []]);
});
