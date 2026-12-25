import test from "node:test";
import assert from "node:assert/strict";

test("a dislike asks what was wrong when that is switched on and the enhancer is on; a like, or the switch off, asks nothing", async () => {
  const { setupDom, teardownDom } = await import("../../composer/tests/_dom.js");
  setupDom();
  try {
    const { default: rating } = await import("./index.js");
    const flush = () => new Promise((r) => setTimeout(r, 20));
    const run = async (ask, enabled, choice, chat = true) => {
      const project = { scenes: [{ id: "a", text: "a dog", source: { type: "t2v" } }], scene_renders: { a: { media: { filename: "a.mp4" }, promptId: "p1", text: "a dog" } }, editor_settings: {} };
      const prefs = { enhance_ask_dislike: ask };
      const app = { project: { project, selected: null, pref: (k, d) => (k in prefs ? prefs[k] : d), setPref: (k, v) => { prefs[k] = v; }, edit: (fn) => fn(project) },
        selection: { focus: "a", pick() {} }, api: { rateTaste: async () => ({}), enhancerRuns: async () => ({ runs: [] }) },
        pipeline: { slots: () => [{ node: "FunUIEnhancePrompt", id: "e", inputs: { enabled, to_chat: chat } }], currentValues: () => ({}), activeModules: () => [{ id: "learner", learns: true, settings: {} }], useful: () => true }, lastRun: { n: 0 }, on: () => () => {} };
      const host = document.createElement("div");
      document.body.append(host);
      rating.setup({ host, app });
      const rateBtn = [...host.querySelectorAll("button")].find((b) => /Rate scene/.test(b.textContent));
      rateBtn.click();
      await flush();
      [...document.querySelectorAll("button, .cx-choice, li, [role=button]")].find((n) => n.textContent.trim().startsWith(choice))?.click();
      await flush();
      const asked = document.body.textContent.includes("What was wrong with it?");
      document.body.innerHTML = "";
      return asked;
    };
    assert.equal(await run(true, true, "Disliked"), true);
    assert.equal(await run(false, true, "Disliked"), false);
    assert.equal(await run(true, false, "Disliked"), false);
    assert.equal(await run(true, true, "Liked"), false);
    assert.equal(await run(true, true, "Disliked", false), false, "a comment needs the conversation");
  } finally { teardownDom(); }
});

test("a rating sent to the enabled enhancer does not claim that Taste taught it", async () => {
  const { setupDom, teardownDom } = await import("../../composer/tests/_dom.js");
  setupDom();
  try {
    const { notTaught } = await import("./index.js");
    const result = { reason: "nothing", why: "this run captured nothing: no learning feature acted on it" };
    const pipeline = (inputs) => ({
      slots: () => [{ node: "FunUIEnhancePrompt", inputs }],
      modulesById: () => ({ taste: {} }),
      activeModules: () => [],
      useful: () => false,
      currentValues: () => ({ taste: {} }),
    });

    assert.equal(notTaught(result, pipeline({ enabled: true, to_chat: true, pass_rating: true })), "");
    assert.match(notTaught(result, pipeline({ enabled: true, pass_rating: false })), /^Taste not taught:/);
    assert.match(notTaught(result, pipeline({ enabled: false, pass_rating: true })), /^Taste not taught:/);
  } finally { teardownDom(); }
});

test("the detailed form saves multiple issues on one clip and reopens them", async () => {
  const { setupDom, teardownDom } = await import("../../composer/tests/_dom.js");
  setupDom();
  try {
    const { default: rating } = await import("./index.js");
    const project = { scenes: [{ id: "a", text: "test", source: { type: "t2v" } }],
      scene_renders: { a: { media: { filename: "video.mp4" }, promptId: "p1", expandedText: "blue kite" } } };
    const sent = [], camera = [];
    const app = { project: { project, edit: (fn) => fn(project), pref: (_, d) => d }, selection: { focus: "a" },
      pipeline: { slots: () => [], activeModules: () => [{ id: "learner", learns: true, settings: {} }], useful: () => true, currentValues: () => ({}) },
      api: { rateShotCamera: async (...args) => camera.push(args), rateTaste: async (...args) => { sent.push(args); return {}; } }, on: () => () => {} };
    const host = document.createElement("div");
    document.body.append(host);
    rating.setup({ host, app });
    const click = async (label) => {
      [...document.querySelectorAll("button")].find((b) => b.textContent.trim().startsWith(label)).click();
      await new Promise((r) => setTimeout(r, 10));
    };
    await click("Rate scene");
    await click("Rate by aspect");
    const fields = [...document.querySelectorAll("select")];
    assert.equal(fields.length, 5);
    for (const [i, code] of [[0, "wrong"], [2, "artifacts"]]) {
      fields[i].value = code;
      fields[i].dispatchEvent(new window.Event("change"));
    }
    await click("Save rating");
    assert.deepEqual(camera, sent);
    assert.deepEqual(sent, [["p1", "disliked", null, { motion: "wrong", quality: "artifacts" }]]);
    assert.equal(project.scenes[0].rating, "Disliked: Wrong motion, Visual artifacts");
    await click("Rate scene");
    await click("Rate by aspect");
    assert.deepEqual([...document.querySelectorAll("select")].map((el) => el.value), ["wrong", "good", "artifacts", "good", "good"]);
    const adherence = document.querySelectorAll("select")[3];
    adherence.value = "both";
    adherence.dispatchEvent(new window.Event("change"));
    await click("Mark details");
    const box = document.querySelector('textarea[aria-label="Missing words"]');
    assert.equal(box.value, "blue kite");
    box.setSelectionRange(0, 4);
    await click("Use marks");
    await click("Save rating");
    assert.deepEqual(sent[1][4], { words: "blue" });
    assert.equal(sent[1][3].adherence, "both");
    assert.equal(camera[1].length, 4);
    await click("Rate scene");
    await click("Rate by aspect");
    await click("Cancel");
    assert.equal(sent.length, 2);
  } finally { teardownDom(); }
});
