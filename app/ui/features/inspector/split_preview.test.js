import test from "node:test";
import assert from "node:assert/strict";
import { setupDom, teardownDom } from "../../composer/tests/_dom.js";
// Its own file: it draws the Project tab once in a document of its own.

test("Split preview asks for the very text a run sends: subject texts, prefix, postfix, without the timed lines", async () => {
  setupDom();
  try {
    const { projectRows } = await import("./project.js");
    const { buildInputs, textsBefore } = await import("../generate/inputs.js");
    const { createDom } = await import("../../shell/dom.js");
    const scene = { id: "a", text: "She walks.\n&10: She sits.", anchor: "rain" };
    const project = { id: "P", scenes: [scene], anchor: "film", postfix: "end", postfix_enabled: true, variables: [{ name: "x", value: "y" }], editor_settings: { shot_numbers: true }, video: {}, frame_rate: 24, num_frames_per_scene: 97 };
    const asked = { preview: [], run: [] };
    const app = { dom: createDom(), promptPrefix: [() => ["<Subject 1> is a woman."], () => { throw new Error("broken"); }], pipeline: { slots: () => [], activeModules: () => [], useful: () => true, currentValues: () => ({}) },
      api: { expandPrompt: async (body) => { asked.preview.push(body); return { text: "done" }; } } };
    const slots = [{ id: "prompt", inputs: { text: "" }, roles: [{ at: "generation.prompt", input: "text" }] }];
    await buildInputs({ project, scene, slots, expand: async (body) => { asked.run.push(body); return { text: "done" }; }, frames: 97, prefix: textsBefore(app, scene, project) });
    const p = { project, scenes: project.scenes, pref: (_k, d) => d, setPref() {} }, host = document.createElement("div");
    host.append(...projectRows(p, slots, app.api, { ...app, project: p }).map((x) => x.node || x).filter((n) => n && n.nodeType));
    document.body.append(host);
    [...host.querySelectorAll("button")].find((b) => b.textContent === "Refresh preview").click();
    await new Promise((r) => setTimeout(r, 20));
    assert.deepEqual(asked.preview, asked.run);
    assert.match(asked.run[0].anchor, /^<Subject 1> is a woman\. rain/);
    assert.equal(asked.run[0].text.includes("She sits"), false);
  } finally { teardownDom(); }
});
