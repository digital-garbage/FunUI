import test, { mock } from "node:test";
import assert from "node:assert/strict";
import { setupDom, teardownDom } from "../../composer/tests/_dom.js";

let story;
test.before(async () => { setupDom(); ({ story } = await import("./index.js")); });
test.after(() => teardownDom());

test("text typed in one project is never split into another one opened before the pause ran out", async () => {
  mock.timers.enable({ apis: ["setTimeout"] });
  const splits = [], edits = [];
  const a = { id: "A", scenes: [{ id: "a1", text: "old" }] }, b = { id: "B", scenes: [{ id: "b1", text: "one" }, { id: "b2", text: "two" }] };
  const heard = new Set();
  const p = { project: a, get scenes() { return this.project.scenes; }, edit: (fn) => { edits.push(this.project?.id); return fn(this.project); }, flush: async () => {} };
  const api = { storyMarkers: async () => ({ markers: ["qcut"] }), storySplit: async (text) => { splits.push(text); return { scenes: [] }; } };
  const app = { project: p, api, on: (f) => { heard.add(f); return () => heard.delete(f); }, dom: { focusOn: () => true, typingIn: () => false }, beforeRun: [] };
  const node = story(app, () => {});
  await Promise.resolve();
  const area = (node.node || node).querySelector("textarea");
  area.value = "typed in A";
  area.dispatchEvent(new window.Event("input", { bubbles: true }));
  p.project = b;                                      // a keyboard-only project switch: no blur, so nothing committed the text
  heard.forEach((f) => f());
  mock.timers.tick(800);
  await new Promise((r) => setImmediate(r));
  assert.deepEqual(splits, [], "A's text was not sent to split for B");
  assert.deepEqual(edits, [], "B's scenes were not rewritten");
  mock.timers.reset();
});


test("Composer cannot overwrite other scenes while cut words are loading or unavailable", async () => {
  const project = { id: "demo", scenes: [{ id: "a", text: "first" }, { id: "b", text: "second" }] };
  let reject;
  const loading = new Promise((_, no) => { reject = no; });
  let reads = 0;
  const app = {
    project: { project, edit: fn => fn(project) },
    api: { storyMarkers: () => reads++ ? Promise.resolve({ markers: [] }) : loading,
      storySplit: async () => assert.fail("a global edit with no cut words needs no split request") },
    on: () => () => {}, dom: { focusOn: () => false, typingIn: () => false }, beforeRun: [],
  };
  const component = story(app, () => {});
  const area = component.node.querySelector("textarea");
  assert.equal(area.disabled, true);
  reject(new Error("unavailable"));
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(area.disabled, true);
  await app.beforeRun[0]();
  assert.equal(project.scenes.length, 2);
  [...component.node.querySelectorAll("button")].find(button => button.textContent.includes("Retry loading cut words")).click();
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(area.disabled, false);
  area.value = "first changed";
  area.dispatchEvent(new window.Event("input", { bubbles: true }));
  await app.beforeRun[0]();
  assert.deepEqual(project.scenes.map(s => s.text), ["first changed", "second"]);
});

test("emptying the global prompt empties the scene's prompt, so a run does not use words that are not on the screen", async () => {
  const project = { id: "demo", scenes: [{ id: "a", text: "a striped zebra" }] };
  const app = { project: { project, edit: (fn) => fn(project) }, api: { storyMarkers: async () => ({ markers: ["qcut"] }), storySplit: async () => assert.fail("nothing to split") },
    on: () => () => {}, dom: { focusOn: () => true, typingIn: () => false }, beforeRun: [] };
  const component = story(app, () => {}), area = component.node.querySelector("textarea");
  await new Promise((resolve) => setImmediate(resolve));
  area.value = ""; area.dispatchEvent(new window.Event("input", { bubbles: true }));
  await app.beforeRun[0]();
  assert.deepEqual(project.scenes, [{ id: "a", text: "" }]);
});
