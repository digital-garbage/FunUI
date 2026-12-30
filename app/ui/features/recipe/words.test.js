// The prompt, length and size of a video come back into a project, and the next run sends the same prompt again.
import test from "node:test";
import assert from "node:assert/strict";
import { keepsRecipe, putRecipe, typedOf } from "./words.js";
import { craft, splitTimed } from "../generate/inputs.js";

const sent = (p, sc, before = []) => { const c = craft(sc, p, splitTimed(sc.text).text, before); return [c.anchor, c.text, c.postfix_enabled === false ? "" : c.postfix].map((x) => String(x || "").trim()).filter(Boolean).join(" "); };
const project = (over = {}) => ({ scenes: [{ id: "a", text: "old" }], anchor: "", postfix: "", num_frames_per_scene: 124, ...over });
const settings = (timed) => [{ node: "FunUI Settings", inputs: { settings: JSON.stringify({ streaming: { timed } }) } }];

test("the typed prompt goes along only while nothing in it was replaced", () => {
  const p = project({ anchor: "Film.", postfix: "35mm" }), scene = { id: "a", text: "a kite\n&10: it falls" };
  assert.deepEqual(typedOf({ project: p, scene, slots: settings("5: wind"), sent: "Film. a kite 35mm" }), { text: "a kite\n&10: it falls", anchor: "Film.", postfix: "35mm", timed: "5: wind" });
  assert.equal(typedOf({ project: p, scene, slots: [], sent: "Film. a red kite 35mm" }), undefined);
  assert.equal(typedOf({ project: p, scene, slots: [], sent: undefined }), undefined);
});

for (const [name, target] of [["the project it came from", { anchor: "Film.", postfix: "35mm" }], ["an empty project", {}], ["a project with words of its own", { anchor: "Cartoon.", postfix: "flat colours" }]]) {
  test(`${name}: the same prompt is sent again`, () => {
    for (const told of [{ typed: { text: "a kite", anchor: "Film.", postfix: "35mm" }, prompt: "Film. a kite 35mm" }, { typed: {}, prompt: "Film. a kite 35mm" }]) {
      const p = project(target), { scene, added } = putRecipe(p, "a", told);
      assert.equal(sent(p, scene), "Film. a kite 35mm");
      assert.equal(added, false);
      const q = project(target), fresh = putRecipe(q, null, told);
      assert.deepEqual([fresh.added, q.scenes.length, q.scenes[0].text, sent(q, fresh.scene)], [true, 2, "old", "Film. a kite 35mm"]);
    }
  });
}

test("what a reference puts before the prompt is not written twice", () => {
  const p = project(), before = () => ["Ann is in <Picture 1>."];
  const { scene } = putRecipe(p, "a", { typed: { text: "she waves", anchor: "Ann is in <Picture 1>. Film.", postfix: "" } }, before);
  assert.deepEqual([scene.anchor, sent(p, scene, before())], ["Film.", "Ann is in <Picture 1>. Film. she waves"]);
});

test("a postfix of its own goes before the timed lines, and the project's is switched off", () => {
  const p = project({ postfix: "flat" });
  const { scene, postfixOff } = putRecipe(p, "a", { typed: { text: "a kite\n&10: falls", anchor: "", postfix: "35mm" } });
  assert.deepEqual([scene.text, postfixOff, p.postfix_enabled], ["a kite 35mm\n&10: falls", true, false]);
});

test("length, size and negative prompt", () => {
  const p = project({ video: { width: 1, other: 2 } });
  const { scene } = putRecipe(p, "a", { prompt: "x", length: 73, width: 640, height: 384, negative: "blurry", takes_negative: true });
  assert.deepEqual([scene.frames_mode, scene.frames, p.video, p.negative], ["custom", 73, { width: 640, height: 384, other: 2 }, "blurry"]);
  const q = project();
  putRecipe(q, "a", { prompt: "x", length: 124, negative: "blurry" });
  assert.deepEqual([q.scenes[0].frames_mode, q.negative], [undefined, undefined]);
});

test("on unless switched off", () => assert.deepEqual([keepsRecipe({}), keepsRecipe({ editor_settings: { video_recipe: false } })], [true, false]));
