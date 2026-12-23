import test from "node:test";
import assert from "node:assert/strict";
import { setupDom, teardownDom } from "../../composer/tests/_dom.js";

test("the triangle on Render saves only the sound, the button itself the video", async () => {
  setupDom();
  const real = globalThis.setTimeout, sent = [];
  globalThis.setTimeout = (fn) => real(fn, 0);
  globalThis.fetch = async (url, init) => {
    if (init && init.method === "POST") sent.push([url.split("/").pop(), JSON.parse(init.body)]);
    return { ok: true, status: 200, json: async () => (url.endsWith("/render") ? { job_id: init && init.method === "POST" ? "j" : null } : { state: "done", media: { filename: "x" }, kept: { name: "x" }, warnings: [] }) };
  };
  try {
    const { default: feature } = await import("./index.js");
    const host = document.createElement("div"); document.body.append(host);
    const scene = { id: "s", kind: "video", source_image: "m", duration_sec: 2 };
    const open = { id: "p", scenes: [scene], scene_renders: { s: { media: { filename: "a.mp4", type: "output" } } }, audio_tracks: [{ id: "t", kind: "detached" }], frame_rate: 25, num_frames_per_scene: 50 };
    const app = { project: { project: open, pref: (_k, d) => d, setPref() {}, stored: async () => {} }, editorSettings: [], actions: [], on: () => () => {}, say() {} };
    feature.setup({ host, app });
    const settle = async (n) => { for (let i = 0; i < 200 && sent.length < n; i += 1) await new Promise((r) => real(r, 5)); await new Promise((r) => real(r, 20)); };
    host.querySelectorAll("button")[0].click(); await settle(1);
    host.querySelector(".cx-btn-more").click(); await new Promise((r) => real(r, 20));
    [...document.querySelectorAll('[role="menuitem"]')].find((b) => /Sound only/.test(b.textContent)).click(); await settle(2);
    assert.deepEqual(sent.filter(([to]) => to === "render").map(([, body]) => body.sound_only), [false, true]);
  } finally { globalThis.setTimeout = real; teardownDom(); }
});

test("a render that was running when the page was loaded again is picked up and told when it is done", async () => {
  setupDom();
  const real = globalThis.setTimeout, asked = [];
  globalThis.setTimeout = (fn) => real(fn, 0);
  let left = 2;
  globalThis.fetch = async (url, init) => {
    asked.push(`${(init && init.method) || "GET"} ${url.split("/api/m/render/")[1]}`);
    return { ok: true, status: 200, json: async () => (url.endsWith("/render") ? { job_id: "j7" } : (left -= 1) > 0 ? { state: "running" } : { state: "done", media: { filename: "x" }, kept: { name: "kept.mp4" }, warnings: [] }) };
  };
  try {
    const { default: feature } = await import("./index.js");
    const host = document.createElement("div"); document.body.append(host);
    let said = 0, heard = null;
    const app = { project: { project: null, pref: (_k, d) => d, setPref() {}, stored: async () => {} }, editorSettings: [], actions: [], on: (fn) => { heard = fn; return () => {}; }, say() { said += 1; } };
    feature.setup({ host, app });
    assert.deepEqual(asked, [], "no project, nothing to ask");
    app.project.project = { id: "p", scenes: [] };
    heard(); heard();
    for (let i = 0; i < 200 && !said; i += 1) await new Promise((r) => real(r, 5));
    assert.equal(said, 1);
    assert.deepEqual(asked, ["GET projects/p/render", "GET projects/p/render/j7", "GET projects/p/render/j7"]);
    assert.equal(host.querySelector("button").disabled, false);
  } finally { globalThis.setTimeout = real; teardownDom(); }
});
