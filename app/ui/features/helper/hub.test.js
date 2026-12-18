import test from "node:test";
import assert from "node:assert/strict";
import { setupDom, teardownDom } from "../../composer/tests/_dom.js";
import feature from "./index.js";

test("the Helper button joins the buttons at the end of the row, shows only when switched on, and leaves nothing behind", async () => {
  setupDom();
  globalThis.MutationObserver = window.MutationObserver;
  try {
    const host = document.createElement("div");
    document.body.append(host);
    let on = false;
    const heard = new Set();
    const app = { project: { pref: () => on, setPref(k, v) { on = v; } }, on: (fn) => { heard.add(fn); return () => heard.delete(fn); }, editorSettings: [], hasModule: () => true, api: {}, dom: { title: () => "" } };
    const later = document.createElement("button");
    later.textContent = "Later";
    host.append(later);
    const off = feature.setup({ host, app });
    const names = () => [...host.children].map((n) => n.textContent);
    assert.deepEqual(names(), ["Later", "Helper"]);
    assert.equal(host.lastElementChild.hidden, true);                    // off until the person turns it on
    on = true; heard.forEach((fn) => fn("change"));
    assert.equal(host.lastElementChild.hidden, false);
    assert.equal(app.editorSettings.length, 1);
    off();
    assert.equal(app.editorSettings.length, 0);
    assert.equal(heard.size, 0);
  } finally { delete globalThis.MutationObserver; teardownDom(); }
});

test("without the prompt enhancer module the feature is hidden", async () => {
  setupDom();
  try {
    const { loadFeatures } = await import("../../shell/features.js");
    const { offer, _reset } = await import("../../shell/mounts.js");
    _reset();
    offer("timeline.status", document.createElement("div"));
    const app = { project: {}, api: {}, editorSettings: [], dom: { title: () => "" } };
    const { mounted, hidden } = await loadFeatures(["x"], { load: async () => ({ default: feature }), app, has: (n) => n in app, modules: () => [] });
    assert.equal(mounted.length, 0);
    assert.equal(hidden.length, 1);
  } finally { teardownDom(); }
});
