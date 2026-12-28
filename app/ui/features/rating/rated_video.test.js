import test from "node:test";
import assert from "node:assert/strict";

test("a picked video of an older take is rated on that take, and the scene keeps the rating of its current one", async () => {
  const { setupDom, teardownDom } = await import("../../composer/tests/_dom.js");
  setupDom();
  try {
    const { default: rating } = await import("./index.js");
    const file = (n) => ({ media: { filename: `${n}.mp4` }, promptId: n });
    const project = { scenes: [{ id: "a", text: "now", rating: "10" }], scene_renders: { a: file("new") }, scene_variants: { a: [{ ...file("old"), text: "a dog", rating: "" }, file("new")] },
      video_clips: [{ id: "v", scene_id: "a", ...file("old"), start_sec: 9, dur_sec: 1, in_sec: 2 }] };
    const sent = [], app = { project: { project, pref: (_k, d) => d, edit: (fn) => fn(project) }, selection: { focus: "a", clip: "v", ids: [], clips: ["v"] }, api: { rateTaste: async (...x) => { sent.push(x); return {}; } },
      pipeline: { slots: () => [], currentValues: () => ({}), activeModules: () => [{ id: "learner", learns: true, settings: {} }], useful: () => true }, on: () => () => {} };
    const host = document.createElement("div");
    document.body.append(host);
    rating.setup({ host, app });
    for (const label of ["Rate scene", "Liked"]) {
      [...document.querySelectorAll("button")].filter((b) => b.textContent.trim().startsWith(label)).pop().click();
      await new Promise((r) => setTimeout(r, 20));
    }
    assert.equal(sent[0][0], "old");
    assert.ok(project.scene_variants.a[0].rating);
    assert.deepEqual([project.scene_variants.a[0].rated.text, project.scenes[0].rating], ["a dog", "10"]);
  } finally { teardownDom(); }
});
