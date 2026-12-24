import test from "node:test";
import assert from "node:assert/strict";
import { setupDom, teardownDom } from "../../composer/tests/_dom.js";
import { _resetNotices } from "../../composer/elements/notice.js";
// Its own file: messages stay in the document they were first shown in.

test("a project that could not be saved is not rendered from its older copy", async () => {
  setupDom();
  const real = globalThis.setTimeout, sent = [];
  globalThis.fetch = async (url, init) => { if (init && init.method === "POST") sent.push(url); return { ok: true, status: 200, json: async () => ({ job_id: null }) }; };
  try {
    const { default: feature } = await import("./index.js");
    const host = document.createElement("div"); document.body.append(host);
    const open = { id: "p", scenes: [{ id: "s", kind: "video", source_image: "m", duration_sec: 2 }], scene_renders: { s: { media: { filename: "a.mp4", type: "output" } } }, frame_rate: 25, num_frames_per_scene: 50 };
    feature.setup({ host, app: { project: { project: open, pref: (_k, d) => d, setPref() {}, stored: async () => { throw new Error("The project could not be saved"); } }, editorSettings: [], actions: [], on: () => () => {}, say() {} } });
    host.querySelectorAll("button")[0].click();
    await new Promise((r) => real(r, 30));
    assert.deepEqual(sent, []);
    assert.match(document.body.textContent, /could not be saved/);
    assert.equal(host.querySelector("button").disabled, false);
  } finally { _resetNotices(); teardownDom(); }
});
