import test from "node:test";
import assert from "node:assert/strict";

test("a rating is written at once, not at the next autosave, and reaches what learns from it while another run is being made", async () => {
  const { setupDom, teardownDom } = await import("../../composer/tests/_dom.js");
  setupDom();
  try {
    const { default: rating } = await import("./index.js");
    const project = { scenes: [{ id: "a", text: "a dog", source: { type: "t2v" } }], scene_renders: { a: { media: { filename: "a.mp4" }, promptId: "run-a", text: "a dog" } } };
    const order = [];
    const app = { project: { project, pref: (k, d) => d, edit: (fn) => { fn(project); }, flush: () => { order.push(`saved ${project.scenes[0].rating}`); return Promise.resolve(); } },
      selection: { focus: "a", pick() {} }, api: { rateTaste: async (id, value) => { order.push(`learned ${id} ${value}`); return {}; } }, generate: { state: () => ({ phase: "running" }) },
      pipeline: { slots: () => [], currentValues: () => ({}), activeModules: () => [{ id: "learner", learns: true, settings: {} }], useful: () => true }, lastRun: { n: 0 }, on: () => () => {} };
    const host = document.createElement("div");
    document.body.append(host);
    rating.setup({ host, app });
    const click = async (label) => { [...document.querySelectorAll("button")].filter((b) => b.textContent.trim().startsWith(label)).pop().click(); await new Promise((r) => setTimeout(r, 20)); };
    await click("Rate scene");
    await click("Liked");
    assert.equal(order.length, 2);
    assert.match(order[0], /^saved ./);
    assert.equal(order[1], "learned run-a liked");
    const sent = [];
    app.api.rateTaste = async (...args) => { sent.push(args); return {}; };
    for (const grade of ["Great", "Exceptional"]) {
      await click("Rate scene");
      await click(grade);
      assert.equal(project.scenes[0].rating, grade);
      assert.deepEqual(sent.at(-1), ["run-a", "liked", null, undefined, undefined, grade.toLowerCase()]);
    }
  } finally { teardownDom(); }
});
