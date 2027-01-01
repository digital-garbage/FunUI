import test from "node:test";
import assert from "node:assert/strict";
import { setupDom, teardownDom } from "../../composer/tests/_dom.js";

test("rating hints wait behind a \"?\", and only a loaded H3 hears about adapters", async () => {
  setupDom();
  try {
    const { default: rating } = await import("./index.js");
    for (const [family, said] of [["h3", /adapters/], ["ltx", /same as Liked/]]) {
      const project = { scenes: [{ id: "a", text: "first" }], scene_renders: { a: { media: { filename: "a.mp4" } } } };
      const app = { project: { project, selected: null, pref: () => "", setPref() {} }, selection: { focus: "a", pick() {} }, api: {},
        pipeline: { slots: () => [{ node: "FunUI Model", inputs: { family } }], currentValues: () => ({}), activeModules: () => [{ id: "learner", learns: true, settings: {} }], useful: () => true }, on: () => () => {} };
      const host = document.createElement("div");
      document.body.replaceChildren(host);
      rating.setup({ host, app });
      [...host.querySelectorAll("button")].find((b) => /Rate scene/.test(b.textContent)).click();
      await new Promise((r) => setTimeout(r, 0));
      const row = [...document.querySelectorAll(".cx-choice-line")].find((n) => n.textContent.startsWith("Exceptional"));
      assert.doesNotMatch(row.textContent, said);
      row.querySelector(".cx-hintmark").click();
      assert.match(document.querySelector(".cx-hintpop").textContent, said);
      assert.equal(document.querySelectorAll(".cx-choice-row").length > 0, true);          // asking about a choice does not pick it
    }
  } finally { teardownDom(); }
});
