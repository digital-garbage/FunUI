import test from "node:test";
import assert from "node:assert/strict";
import { notTaught } from "./index.js";

const ps = (key, learning = true) => { const taste = { id: "taste" }; return { modulesById: () => ({ taste }), activeModules: () => [taste, { id: "judge", needs_key: true }], useful: () => true, currentValues: () => ({ taste: { key }, judge: { enabled: learning } }) }; };

test("the not-taught reason blames a missing key only when the run captured nothing, a learner is on, and no key is set", () => {
  const nothing = { why: "this run captured nothing", reason: "nothing" }, forgotten = { why: "a new Generate started", reason: "forgotten" };
  assert.match(notTaught(nothing, ps("")), /captured nothing, and no Taste key is set/);
  assert.match(notTaught(forgotten, ps("")), /new Generate started/, "the key cleared after the run is not why");
  assert.match(notTaught(nothing, ps("", false)), /captured nothing/, "nothing learns anyway: a key would not have helped");
  assert.match(notTaught(nothing, ps("portraits")), /captured nothing/);
  assert.equal(notTaught({ recorded: ["vel"], why: null }, ps("")), "");
});

test("the scene picker lists every scene and picking one selects it like the timeline does", async () => {
  const { setupDom, teardownDom } = await import("../../composer/tests/_dom.js");
  setupDom();
  try {
    const { default: rating, sceneItems } = await import("./index.js");
    const project = { scenes: [{ id: "a", text: "first" }, { id: "b", text: "" }], scene_renders: { a: { media: { filename: "a.mp4" } } } };
    assert.deepEqual(sceneItems(project).map((i) => i.label), ["Scene 1", "Scene 2"]);
    assert.deepEqual(sceneItems(null), []);
    const picked = [];
    const app = { project: { project, selected: null, pref: () => "" , setPref() {} }, selection: { focus: "a", pick: (id) => { picked.push(id); } }, api: {}, pipeline: { slots: () => [], currentValues: () => ({}), activeModules: () => [{ id: "learner", learns: true, settings: {} }], useful: () => true }, on: () => () => {} };
    const host = document.createElement("div");
    document.body.append(host);
    rating.setup({ host, app });
    const button = host.querySelector("button");
    assert.match(button.textContent, /Scene 1/);
    button.click();
    const entries = [...document.querySelectorAll(".cx-menu-item")];
    assert.equal(entries.length, 2);
    entries[1].click();
    assert.deepEqual(picked, ["b"]);
  } finally { teardownDom(); }
});

test("the rating button is absent while nothing that learns from ratings is on, and the Comment button needs the enhancer", async () => {
  const { setupDom, teardownDom } = await import("../../composer/tests/_dom.js");
  setupDom();
  try {
    const { default: rating } = await import("./index.js");
    const project = { scenes: [{ id: "a", text: "first" }], scene_renders: { a: { media: { filename: "a.mp4" } } } };
    const make = (slots, modules) => {
      const app = { project: { project, selected: null, pref: () => "", setPref() {} }, selection: { focus: "a", pick() {} }, api: {},
        pipeline: { slots: () => slots, currentValues: () => ({}), activeModules: () => modules, useful: () => true }, on: () => () => {} };
      const host = document.createElement("div");
      document.body.append(host);
      rating.setup({ host, app });
      return host.textContent;
    };
    assert.doesNotMatch(make([], []), /Rate scene|Scene 1/);
    assert.match(make([], [{ id: "learner", learns: true, settings: {} }]), /Rate scene/);
    assert.match(make([{ node: "FunUIEnhancePrompt", inputs: { enabled: true, to_chat: true, pass_rating: true } }], []), /Rate scene/);
    assert.doesNotMatch(make([{ node: "FunUIEnhancePrompt", inputs: { enabled: false, comment_button: true } }], []), /Comment/);
    // Switching the conversation off takes the button away at once, though its own switch stays on; switching it on brings it back.
    const slot = { node: "FunUIEnhancePrompt", inputs: { enabled: true, to_chat: true, comment_button: true } }, host = document.createElement("div");
    let changed;
    rating.setup({ host, app: { project: { project, selected: null, pref: () => "", setPref() {} }, selection: { focus: "a", pick() {} }, api: {}, on: () => () => {},
      pipeline: { slots: () => [slot], currentValues: () => ({}), activeModules: () => [], useful: () => true, subscribe: (fn) => { changed = fn; return () => {}; } } } });
    assert.match(host.textContent, /Comment/);
    slot.inputs.to_chat = false; changed();
    assert.doesNotMatch(host.textContent, /Comment/);
    slot.inputs.to_chat = true; changed();
    assert.match(host.textContent, /Comment/);
  } finally { teardownDom(); }
});
