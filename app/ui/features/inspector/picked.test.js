import test from "node:test";
import assert from "node:assert/strict";
import { setupDom } from "../../composer/tests/_dom.js";

test("the Scene tab shows the clip picked on the timeline, and none while nothing is picked", async () => {
  setupDom();
  const { default: inspector } = await import("./index.js");
  const { createSelection } = await import("../../shell/selection.js");
  const scenes = [{ id: "a", text: "first words" }, { id: "b", text: "second words" }];
  const project = { id: "P", scenes, frame_rate: 25, num_frames_per_scene: 97, video: {} };
  let selected = "a";
  const p = { project, scenes, get selectedId() { return selected; }, get selected() { return scenes.find((s) => s.id === selected); },
    select: (id) => { selected = id; }, setText() {}, setScene() {}, edit() {}, pref: (_k, d) => d, setPref() {} };
  const app = { project: p, api: {}, on: () => () => {}, dom: { typingIn: () => false }, timelineSelection: {} };
  app.selection = createSelection({ project: p });
  const host = document.createElement("div");
  document.body.append(host);
  const off = inspector.setup({ host, app });
  const words = () => [...host.querySelectorAll("textarea")].map((t) => t.value);

  assert.match(host.textContent, /No clip picked/);
  assert.equal(words().length, 0);
  app.selection.pick("b");
  assert.ok(words().includes("second words"));
  app.selection.pick("b", { additive: true });          // picked off again
  assert.match(host.textContent, /No clip picked/);
  app.selection.pick("b");
  app.selection.clear();                                // a click on the empty timeline
  assert.match(host.textContent, /No clip picked/);
  app.selection.pick("b");                              // the same clip once more
  assert.ok(words().includes("second words"));
  off();
});
