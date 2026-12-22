import test from "node:test";
import assert from "node:assert/strict";
import { setupDom, teardownDom } from "../../composer/tests/_dom.js";

test("the arrow beside Render saves only the sound, the button itself the video", async () => {
  setupDom();
  const real = globalThis.setTimeout, sent = [];
  globalThis.setTimeout = (fn) => real(fn, 0);
  globalThis.fetch = async (url, init) => {
    if (init && init.method === "POST") sent.push([url.split("/").pop(), JSON.parse(init.body)]);
    return { ok: true, status: 200, json: async () => (url.endsWith("/render") ? { job_id: "j" } : url.endsWith("import-clip") ? { media: { name: "x" } } : { state: "done", media: { filename: "x" }, warnings: [] }) };
  };
  try {
    const { default: feature } = await import("./index.js");
    const host = document.createElement("div"); document.body.append(host);
    const scene = { id: "s", kind: "video", source_image: "m", duration_sec: 2 };
    const open = { id: "p", scenes: [scene], scene_renders: { s: { media: { filename: "a.mp4", type: "output" } } }, audio_tracks: [{ id: "t", kind: "detached" }], frame_rate: 25, num_frames_per_scene: 50 };
    const app = { project: { project: open, pref: (_k, d) => d, setPref() {}, flush: async () => {} }, editorSettings: [], actions: [], on: () => () => {}, say() {} };
    feature.setup({ host, app });
    const settle = async (n) => { for (let i = 0; i < 200 && sent.length < n; i += 1) await new Promise((r) => real(r, 5)); await new Promise((r) => real(r, 20)); };
    host.querySelectorAll("button")[0].click(); await settle(2);
    host.querySelectorAll("button")[1].click(); await new Promise((r) => real(r, 20));
    [...document.querySelectorAll('[role="menuitem"]')].find((b) => /Sound only/.test(b.textContent)).click(); await settle(4);
    assert.deepEqual(sent.filter(([to]) => to === "render").map(([, body]) => body.sound_only), [false, true]);
  } finally { globalThis.setTimeout = real; teardownDom(); }
});
