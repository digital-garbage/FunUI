// "Use these settings" on a video: the answer goes into the scene and the pipeline, and its Undo takes both back.
import test from "node:test";
import assert from "node:assert/strict";
import { setupDom, teardownDom } from "../../composer/tests/_dom.js";

let hub;
test.before(async () => { setupDom(); hub = (await import("./index.js")).default; });
test.after(() => teardownDom());

function rig({ refused = [], answer = {}, fail = "" } = {}) {
  const calls = [], prefs = {}, before = { id: "P", scenes: [{ id: "a", text: "old" }], anchor: "", postfix: "", num_frames_per_scene: 124 };
  const project = { project: structuredClone(before), get scenes() { return this.project.scenes; }, edit(fn) { return fn(this.project); }, undo() { calls.push("undo scene"); this.project = structuredClone(before); }, pref: (k, d) => prefs[k] ?? d, setPref: (k, v) => { prefs[k] = v; } };
  let step = null;
  const app = { project, videoMenu: [], mediaMenu: [], editorSettings: [], selection: { pick: (id) => calls.push(`pick ${id}`) },
    api: { recipe: async (file) => { calls.push(file); if (fail) throw new Error(fail); return { slots: [{ id: "new" }], missing: [], project: { prompt: "a kite", typed: { text: "a kite", anchor: "", postfix: "" }, seed: 7 }, ...answer }; } },
    pipeline: { settled: async () => true, snapshot: () => ({ slots: [{ id: "old" }], removed: ["x"] }), restore: async (snap) => { calls.push(snap); return { refused }; } },
    pipelineHistory: { last: () => step, together: async (make, also) => { const r = await make(); step = { also }; return r; }, undo: async () => { calls.push("undo pipeline"); if (step.also) await step.also.undo(); step = null; return ""; } } };
  const off = hub.setup({ app });
  return { app, calls, prefs, off };
}
const settle = () => new Promise((r) => setTimeout(r, 10));
const texts = () => document.body.textContent;
const press = (label) => [...document.querySelectorAll("button")].filter((b) => b.textContent === label).at(-1).click();

test("a video's menu puts its settings into its scene and the pipeline; Undo takes back both and the seed", async () => {
  const { app, calls, prefs } = rig();
  const media = { filename: "x.mp4", subfolder: "", type: "temp" };
  app.videoMenu[0]({ media, sceneId: "a" })[0].run();
  await settle();
  assert.deepEqual(calls, [media, { slots: [{ id: "new" }], removed: ["x"] }, "pick a"]);
  assert.deepEqual([app.project.scenes[0].text, prefs.random_seed], ["a kite", false]);
  press("Undo");
  await settle();
  assert.deepEqual([calls.slice(3), app.project.scenes[0].text, prefs.random_seed], [["undo scene", "undo pipeline"], "old", true]);
});

test("a pipeline that is refused leaves the scene and the seed as they were", async () => {
  const { app, prefs } = rig({ refused: ["not now"] });
  app.videoMenu[0]({ media: { filename: "x.mp4" }, sceneId: "a" })[0].run();
  await settle();
  assert.deepEqual([app.project.scenes[0].text, prefs.random_seed], ["old", true]);
  assert.match(texts(), /could not be used: not now/);
});

test("a file without settings, missing models and pictures are said", async () => {
  const none = rig({ fail: "This file holds no settings." });
  none.app.mediaMenu[0]({ id: "m1" }, { kind: "video", filename: "m1.mp4" })[0].run();
  await settle();
  assert.deepEqual([none.calls, none.app.project.scenes.length], [[{ media_id: "m1" }], 1]);
  assert.match(texts(), /holds no settings/);
  const some = rig({ answer: { missing: ["te.safetensors"], project: { prompt: "x", pictures: { source_image: 1 } } } });
  some.app.mediaMenu[0]({ id: "m1" }, { kind: "video", filename: "m1.mp4" })[0].run();
  await settle();
  assert.equal(some.app.project.scenes.length, 2);            // a file from the bin belongs to no scene: it gets one
  assert.match(texts(), /does not have: te\.safetensors[\s\S]*1 picture of yours/);
});

test("offered only where a file can hold settings", () => {
  const { app, off } = rig();
  assert.deepEqual([app.videoMenu[0]({ media: { filename: "x.jpg" } }).length, app.mediaMenu[0]({ id: "s" }, { kind: "audio", filename: "s.wav" }).length, app.mediaMenu[0]({ id: "s" }, undefined).length], [0, 0, 0]);
  off();
  assert.deepEqual([app.videoMenu, app.mediaMenu], [[], []]);
});
