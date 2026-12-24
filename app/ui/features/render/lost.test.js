import test from "node:test";
import assert from "node:assert/strict";
import { setupDom, teardownDom } from "../../composer/tests/_dom.js";
import { _resetNotices } from "../../composer/elements/notice.js";

test.before(() => setupDom());
test.after(() => teardownDom());

for (const [what, gone] of [["ended while the page was away is told", false], ["was cut off because the app closed is said", true]]) test(`a render that ${what}`, async () => {
  const real = globalThis.setTimeout, kept = new Map([["funui.render", JSON.stringify({ project: "p", job: "j7" })]]);
  globalThis.setTimeout = (fn, ms) => { const t = real(fn, ms > 1500 && !gone ? ms : 0); t.unref(); return t; };          // a short message stays up here; a lost render must stay by itself
  globalThis.sessionStorage = { getItem: (k) => kept.get(k) ?? null, setItem: (k, v) => kept.set(k, v), removeItem: (k) => kept.delete(k) };
  globalThis.fetch = async (url) => (url.endsWith("/render") ? { ok: true, status: 200, json: async () => ({ job_id: null }) }
    : gone ? { ok: false, status: 404, json: async () => ({ detail: "Render job not found." }) } : { ok: true, status: 200, json: async () => ({ state: "done", media: { filename: "x" }, kept: { name: "kept.mp4" } }) });
  try {
    const { default: feature } = await import("./index.js");
    const host = document.createElement("div"); document.body.append(host);
    feature.setup({ host, app: { project: { project: { id: "p", scenes: [] }, pref: (_k, d) => d }, editorSettings: [], actions: [], on: () => () => {}, say() {} } });
    for (let i = 0; i < 200 && kept.size; i += 1) await new Promise((r) => real(r, 5));
    assert.equal(kept.size, 0, "said once");
    await new Promise((r) => real(r, 20));
    assert.match(document.body.textContent, gone ? /cut off, because FunUI was closed/ : /kept\.mp4/);
  } finally { _resetNotices(); globalThis.setTimeout = real; delete globalThis.sessionStorage; }
});
