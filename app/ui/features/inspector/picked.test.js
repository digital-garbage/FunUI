import test from "node:test";
import assert from "node:assert/strict";
import { setupDom } from "../../composer/tests/_dom.js";

test("the Scene tab shows what is picked on the timeline, and none while nothing is picked", async () => {
  setupDom();
  const { default: inspector } = await import("./index.js");
  const { createSelection } = await import("../../shell/selection.js");
  const scenes = [{ id: "a", text: "first words" }, { id: "b", text: "second words" }];
  const video_clips = [{ id: "v", scene_id: "b", media: { filename: "b.mp4" }, start_sec: 0, dur_sec: 2, in_sec: 0 }, { id: "w", scene_id: null, media_ref: "m9", start_sec: 2, dur_sec: 3, in_sec: 0 }];
  const project = { id: "P", scenes, video_clips, frame_rate: 25, num_frames_per_scene: 97, video: {} };
  let selected = "a";
  const p = { project, scenes, get selectedId() { return selected; }, get selected() { return scenes.find((s) => s.id === selected); },
    select: (id) => { selected = id; }, setText() {}, setScene() {}, edit() {}, pref: (_k, d) => d, setPref() {} };
  const app = { project: p, api: {}, on: () => () => {}, dom: { typingIn: () => false }, timelineSelection: {}, addMenu: [], clipTags: [], sceneSections: [] };
  const offFx = (await import("../clipfx/index.js")).default.setup({ host: document.createElement("div"), app: { ...app, get selection() { return app.selection; } } });
  app.selection = createSelection({ project: p });
  const host = document.createElement("div");
  document.body.append(host);
  const off = inspector.setup({ host, app });
  const words = () => [...host.querySelectorAll("textarea")].map((t) => t.value);

  assert.match(host.textContent, /Nothing picked/);
  assert.equal(words().length, 0);
  app.selection.pick("b");
  assert.ok(words().includes("second words"));
  app.selection.pick("b", { additive: true });          // picked off again
  assert.match(host.textContent, /Nothing picked/);
  app.selection.pick("b");
  app.selection.clear();                                // a click on the empty timeline
  assert.match(host.textContent, /Nothing picked/);
  app.selection.pick("b");                              // the same scene once more
  assert.ok(words().includes("second words"));
  app.selection.pickClip("v");                          // a video: its own settings under those of the scene that made it
  assert.ok(words().includes("second words"));
  assert.match(host.textContent, /Video 1 on the timeline.*Scene 2/);
  app.selection.pickClip("w");                          // a file of the media bin: no scene made it
  assert.deepEqual(words(), []);
  assert.match(host.textContent, /Video 2 on the timeline.*a file of the media bin/);
  off(); offFx();
});
