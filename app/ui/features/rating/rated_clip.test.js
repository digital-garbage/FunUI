import test from "node:test";
import assert from "node:assert/strict";

test("a reason belongs to the rated clip, and a pick for a replaced render says it was not used", async () => {
  const { setupDom, teardownDom } = await import("../../composer/tests/_dom.js");
  setupDom();
  try {
    const { default: rating } = await import("./index.js");
    const project = { scenes: [{ id: "a", text: "a dog", source: { type: "t2v" } }], scene_renders: { a: { media: { filename: "a.mp4" }, promptId: "run-a", text: "a dog" } } };
    const prefs = { enhance_ask_dislike: true }, sent = [];
    const app = { project: { project, pref: (k, d) => (k in prefs ? prefs[k] : d), setPref: (k, v) => { prefs[k] = v; }, edit: (fn) => fn(project) },
      selection: { focus: "a", pick() {} }, api: { rateTaste: async (...args) => { sent.push(args); return {}; }, enhancerRuns: async () => ({ runs: [{ prompt_id: "run-a", chat_id: 1 }, { prompt_id: "run-b", chat_id: 2 }] }) },
      pipeline: { slots: () => [{ node: "FunUIEnhancePrompt", id: "e", inputs: { enabled: true, to_chat: true } }], currentValues: () => ({}), activeModules: () => [{ id: "learner", learns: true, settings: {} }], useful: () => true }, lastRun: { n: 0 }, on: () => () => {} };
    const host = document.createElement("div");
    document.body.append(host);
    rating.setup({ host, app });
    const wait = () => new Promise((r) => setTimeout(r, 20));
    const click = async (label) => {
      [...document.querySelectorAll("button")].filter((b) => b.textContent.trim().startsWith(label)).pop().click();
      await wait();
    };
    await click("Rate scene");
    await click("Disliked");
    document.querySelector("dialog input, dialog textarea, .cx-modal input, .cx-modal textarea").value = "too slow";
    document.querySelector(".cx-modal input, .cx-modal textarea").dispatchEvent(new window.Event("input"));
    await click("Send");
    assert.equal(prefs.enhance_chat[0].run, "run-a");
    await click("Rate scene");
    project.scene_renders.a = { ...project.scene_renders.a, promptId: "run-c" };
    await click("Liked");
    assert.equal(sent.length, 1);
    assert.match(document.body.textContent, /Not rated: this scene got a new render/);
  } finally { teardownDom(); }
});
