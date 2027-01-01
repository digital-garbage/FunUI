import test from "node:test";
import assert from "node:assert/strict";
import { setupDom, teardownDom } from "../../composer/tests/_dom.js";

let backendSetupNotice, resetNotices;
test.before(async () => {
  setupDom();
  ({ backendSetupNotice } = await import("./setup.js"));
  ({ _resetNotices: resetNotices } = await import("../../composer/elements/notice.js"));
});
test.after(() => teardownDom());
test.afterEach(() => { resetNotices(); document.body.replaceChildren(); });
const tick = () => new Promise((r) => setTimeout(r, 10));
const click = (label) => [...document.querySelectorAll("button")].find((b) => b.textContent.includes(label)).click();

test("the backend notice opens selected actions and updates only after installs and downloads finish", async () => {
  const calls = [];
  let addon = "available", model = "absent";
  const app = {
    api: {
      backend: async () => ({ phase: "connected" }),
      addons: async () => [{ id: "camera", title: "Camera", state: addon }],
      setAddon: async () => { calls.push("install"); addon = "restart_required"; },
      gitBackend: async () => ({ behind: true, say: "Other version" }),
      gitBackendSwitch: async () => { calls.push("update"); return { restarting: true }; },
      vedaState: async () => ({ models: [{ id: "r2va", title: "R2VA", size: 100, state: model }], license: { name: "test licence", url: "https://example.com" } }),
      vedaDownload: async () => { calls.push("download"); model = "ready"; },
      health: async () => ({ maintenance: { phase: "idle" } }),
    },
    pipeline: { ensureLoaded: async () => {}, currentValues: () => ({ sla: { enabled: true, method: "veda" } }) },
    project: { pref: () => ["camera"] }, dom: { openTab: () => {} }, installs: {}, maintenance: { restart: async () => calls.push("restart") },
  };
  const stop = backendSetupNotice(app);
  await tick();
  click("Check backend…");
  await tick();
  assert.match(document.body.textContent, /Install or enable Camera/);
  assert.match(document.body.textContent, /Download Veda R2VA/);
  assert.match(document.body.textContent, /test licence/);
  click("Apply selected");
  await tick();
  assert.deepEqual(calls, ["install", "download"]);
  click("Update and restart");
  await tick();
  assert.deepEqual(calls, ["install", "download", "update"]);
  assert.equal(app.installs.setupRunning, false);
  stop();
});

for (const withUpdate of [false, true]) test(`a failed module keeps the download result and offers one restart (update: ${withUpdate})`, async () => {
  let model = "absent", restarts = 0, updates = 0;
  const app = {
    api: {
      backend: async () => ({ phase: "connected" }), addons: async () => [{ id: "camera", title: "Camera", state: "available" }],
      setAddon: async () => { throw new Error("network failed"); }, gitBackend: async () => ({ behind: withUpdate }),
      gitBackendSwitch: async () => { updates++; return { restarting: true }; },
      vedaState: async () => ({ models: [{ id: "r2va", title: "R2VA", size: 100, state: model }], license: { name: "test licence", url: "https://example.com" } }),
      vedaDownload: async () => { model = "ready"; }, health: async () => ({ maintenance: { phase: "idle" } }),
    },
    pipeline: { ensureLoaded: async () => {}, currentValues: () => ({ sla: { enabled: true, method: "veda" } }) },
    project: { pref: () => ["camera"] }, dom: { openTab: () => {} }, installs: {}, maintenance: { restart: async () => { restarts++; } },
  };
  const stop = backendSetupNotice(app);
  await tick(); click("Check backend…"); await tick(); click("Apply selected"); await tick();
  assert.match(document.body.textContent, /network failed/);
  if (withUpdate) {
    click("Later");
    await tick();
  }
  assert.equal(updates, 0);
  assert.equal(restarts, withUpdate ? 0 : 1);
  assert.equal(app.installs.setupRunning, false);
  stop();
});

test("an unfinished Veda download holds the selected backend update", async () => {
  let model = "absent", updates = 0;
  const app = {
    api: {
      backend: async () => ({ phase: "connected" }), addons: async () => [],
      gitBackend: async () => ({ behind: true }), gitBackendSwitch: async () => { updates++; return { restarting: true }; },
      vedaState: async () => ({ models: [{ id: "r2va", title: "R2VA", size: 100, state: model }], license: { name: "test licence", url: "https://example.com" } }),
      vedaDownload: async () => { model = "downloading"; }, health: async () => ({ maintenance: { phase: "idle" } }),
    },
    pipeline: { ensureLoaded: async () => {}, currentValues: () => ({ sla: { enabled: true, method: "veda" } }) },
    project: { pref: () => [] }, dom: { openTab: () => {} }, installs: {}, maintenance: { restart: async () => {} },
  };
  const stop = backendSetupNotice(app);
  await tick(); click("Check backend…"); await tick(); click("Apply selected"); await tick();
  assert.equal(updates, 0);
  assert.equal(app.installs.setupRunning, true);
  model = "ready";
  await new Promise((r) => setTimeout(r, 1600));
  assert.equal(updates, 0);
  click("Update and restart");
  await tick();
  assert.equal(updates, 1);
  assert.equal(app.installs.setupRunning, false);
  stop();
});


test("a backend predating Veda still offers its selected update", async () => {
  let updates = 0;
  const app = {
    api: {
      backend: async () => ({ phase: "connected" }), addons: async () => [],
      gitBackend: async () => ({ behind: true }),
      gitBackendSwitch: async () => { updates++; return { restarting: true }; },
      vedaState: async () => { throw Object.assign(new Error("HTTP 404"), { status: 404 }); },
      health: async () => ({ maintenance: { phase: "idle" } }),
    },
    pipeline: { ensureLoaded: async () => {}, currentValues: () => ({}) },
    project: { pref: () => [] }, installs: {},
  };
  const stop = backendSetupNotice(app);
  try {
    await tick(); click("Check backend…"); await tick(); click("Apply selected"); await tick();
    assert.equal(updates, 0);
    click("Update and restart"); await tick();
    assert.equal(updates, 1);
  } finally { stop(); }
});


test("the checklist reports when the backend restart never confirms the update", async () => {
  const app = {
    api: {
      backend: async () => ({ phase: "connected" }), addons: async () => [], gitBackend: async () => ({ behind: true }),
      gitBackendSwitch: async () => ({ restarting: true, confirmed: false, say: "Restart not confirmed" }),
      vedaState: async () => ({ models: [] }), health: async () => ({ maintenance: { phase: "idle" } }),
    },
    pipeline: { ensureLoaded: async () => {}, currentValues: () => ({}) }, project: { pref: () => [] }, installs: {},
  };
  const stop = backendSetupNotice(app);
  try {
    await tick(); click("Check backend…"); await tick(); click("Apply selected"); await tick();
    click("Update and restart"); await tick();
    assert.match(document.body.textContent, /Restart not confirmed/);
    assert.doesNotMatch(document.body.textContent, /Backend updated/);
  } finally { stop(); }
});


test("Don't show again survives reopening the app and keeps the manual check available", async () => {
  const app = {
    api: { backend: async () => ({ phase: "connected" }), addons: async () => [],
      gitBackend: async () => ({ behind: false }), vedaState: async () => ({ models: [] }) },
    pipeline: { ensureLoaded: async () => {}, currentValues: () => ({}) }, project: { pref: () => [] }, installs: {},
  };
  globalThis.localStorage = window.localStorage;          // jsdom has it on window only; the page has both
  let stop = backendSetupNotice(app);
  try {
    await tick();
    click("Don’t show again");
    assert.doesNotMatch(document.body.textContent, /Backend setup/);
    stop();
    stop = backendSetupNotice(app);
    await tick();
    assert.doesNotMatch(document.body.textContent, /Backend setup/);
    await app.installs.openBackendSetup();
    assert.match(document.body.textContent, /No missing project modules/);
  } finally { stop(); localStorage.removeItem("funui_backend_setup_hidden"); delete globalThis.localStorage; }
});

for (const blips of [1, 6]) test(`the update dialog still follows when the Veda state cannot be read and health fails ${blips} times after an install`, async () => {
  globalThis.__blips = blips;
  let addon = "available", updates = 0, healthCalls = 0;
  const app = {
    api: {
      backend: async () => ({ phase: "connected" }), addons: async () => [{ id: "camera", title: "Camera", state: addon }],
      setAddon: async () => { addon = "restart_required"; }, gitBackend: async () => ({ behind: true, say: "Other branch" }),
      gitBackendSwitch: async () => { updates++; return { restarting: true }; },
      vedaState: async () => { const e = new Error("server error"); e.status = 500; throw e; },
      health: async () => { if (healthCalls++ >= 1 && healthCalls <= (globalThis.__blips ?? 1) + 1) throw new Error("blip"); return { maintenance: { phase: "idle" } }; },
    },
    pipeline: { ensureLoaded: async () => {}, currentValues: () => ({}) },
    project: { pref: () => ["camera"] }, dom: { openTab: () => {} }, installs: {}, maintenance: { restart: async () => {} },
  };
  const stop = backendSetupNotice(app);
  await tick(); click("Check backend…"); await tick(); click("Apply selected"); await new Promise((r) => setTimeout(r, blips > 3 ? 4400 : 1400));
  click("Update and restart");
  await tick();
  assert.equal(updates, 1);
  delete globalThis.__blips;
  stop();
});

test("one failed add-on list read while installing is asked again, not reported as a failed install", async () => {
  let addon = "available", reads = 0, installed = false;
  const app = {
    api: {
      backend: async () => ({ phase: "connected" }),
      addons: async () => { if (installed && reads++ === 0) throw new Error("busy"); return [{ id: "camera", title: "Camera", state: addon }]; },
      setAddon: async () => { installed = true; addon = "restart_required"; }, gitBackend: async () => ({ behind: false }),
      vedaState: async () => ({ models: [] }), health: async () => ({ maintenance: { phase: "idle" } }),
    },
    pipeline: { ensureLoaded: async () => {}, currentValues: () => ({}) },
    project: { pref: () => ["camera"] }, dom: { openTab: () => {} }, installs: {}, maintenance: { restart: async () => {} },
  };
  const stop = backendSetupNotice(app);
  await tick(); click("Check backend…"); await tick(); click("Apply selected"); await new Promise((r) => setTimeout(r, 1500));
  assert.doesNotMatch(document.body.textContent, /Installation did not finish|busy/);
  stop();
});

test("an update that finds the backend already on this code still restarts it for what was installed", async () => {
  let addon = "available", restarts = 0;
  const app = {
    api: {
      backend: async () => ({ phase: "connected" }), addons: async () => [{ id: "camera", title: "Camera", state: addon }],
      setAddon: async () => { addon = "restart_required"; }, gitBackend: async () => ({ behind: true, say: "Other version" }),
      gitBackendSwitch: async () => ({ restarting: false, blocked: false, say: "" }),
      vedaState: async () => ({ models: [] }), health: async () => ({ maintenance: { phase: "idle" } }),
    },
    pipeline: { ensureLoaded: async () => {}, currentValues: () => ({}) },
    project: { pref: () => ["camera"] }, dom: { openTab: () => {} }, installs: {}, maintenance: { restart: async () => { restarts++; } },
  };
  const stop = backendSetupNotice(app);
  await tick(); click("Check backend…"); await tick(); click("Apply selected"); await new Promise((r) => setTimeout(r, 300));
  for (let i = 0; i < 40 && ![...document.querySelectorAll("button")].some((b) => b.textContent.includes("Update and restart")); i++) await new Promise((r) => setTimeout(r, 100));
  click("Update and restart");
  for (let i = 0; i < 40 && !restarts; i++) await new Promise((r) => setTimeout(r, 100));
  assert.equal(restarts, 1);
  stop();
});

test("Check backend names what saving a video is missing on the backend", async () => {
  const app = {
    api: { backend: async () => ({ phase: "connected" }), addons: async () => [], gitBackend: async () => ({}), vedaState: async () => null,
      videoEncoding: async () => ({ rows: [{ level: "ok", area: "video", text: "ffmpeg version 6" }, { level: "warn", area: "video", text: "libnvidia-encode.so.1 is missing." },
        { level: "warn", text: "a check of an older backend, not about video" }] }) },
    pipeline: { ensureLoaded: async () => {}, currentValues: () => ({}) }, project: { pref: () => [] }, installs: {},
  };
  const stop = backendSetupNotice(app);
  await app.installs.openBackendSetup();
  assert.match(document.body.textContent, /libnvidia-encode\.so\.1 is missing/);
  assert.doesNotMatch(document.body.textContent, /older backend|ffmpeg version|No missing/);
  stop();
});

test("Check backend offers to fix a missing encoder library, and no restart follows", async () => {
  let state = "idle", restarts = 0;
  const shown = [];
  const app = {
    api: { backend: async () => ({ phase: "connected" }), addons: async () => [], gitBackend: async () => ({}), vedaState: async () => ({ models: [] }), health: async () => ({}),
      videoEncoding: async () => ({ rows: [{ level: "warn", area: "video", fix: "nvenc", text: "libnvidia-encode.so.1 is missing." }] }),
      encoderFix: async (what) => { assert.equal(what, "nvenc"); state = "running"; },
      encoderFixState: async () => { const now = { state, doing: "Downloading: 120 of 400 MB" }; if (state === "running") { shown.push(1); state = "done"; } return now; } },
    pipeline: { ensureLoaded: async () => {}, currentValues: () => ({}) }, project: { pref: () => [] }, installs: {}, maintenance: { restart: async () => { restarts++; } },
  };
  const stop = backendSetupNotice(app);
  await app.installs.openBackendSetup();
  assert.match(document.body.textContent, /Fix: install NVIDIA's video encoder library/);
  click("Apply selected"); await tick();
  assert.match(document.body.textContent, /120 of 400 MB/);
  await new Promise((r) => setTimeout(r, 1600));
  assert.equal(state, "done");
  assert.match(document.body.textContent, /Backend setup finished/);
  assert.equal(restarts, 0);
  stop();
});

test("Check backend measures the connection when asked", async () => {
  let started = 0;
  const app = {
    api: { backend: async () => ({ phase: "connected" }), addons: async () => [], gitBackend: async () => ({}), vedaState: async () => null,
      speedTest: async () => { started++; }, speedTestState: async () => ({ state: "done", say: "Upload 3.00 MB/s, download 1.00 MB/s (8 MB test)." }) },
    pipeline: { ensureLoaded: async () => {}, currentValues: () => ({}) }, project: { pref: () => [] }, installs: {},
  };
  const stop = backendSetupNotice(app);
  await app.installs.openBackendSetup();
  assert.equal(started, 0);
  click("Test"); await tick();
  assert.equal(started, 1);
  assert.match(document.body.textContent, /download 1\.00 MB\/s/);
  stop();
});
