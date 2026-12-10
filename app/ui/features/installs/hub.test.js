import test from "node:test";
import assert from "node:assert/strict";
import { setupDom, teardownDom } from "../../composer/tests/_dom.js";

let hub, describe, size;
test.before(async () => { setupDom(); const m = await import("./index.js"); hub = m.default; describe = m.describe; size = m.size; });
test.after(() => teardownDom());

const running = { phase: "installing", what: ["A add-on", "B add-on"], finished: ["A add-on"], current: "B add-on",
  progress: { stage: "Downloading", file: "spacy-3.8.18-cp312.whl", done: 5000000, total: 30000000, speed: 2500000 } };

test("the card says each add-on's state, the file, the stage and the speed", () => {
  const d = describe(running);
  assert.deepEqual(d.rows.map((r) => r.state), ["done", "now"]);
  assert.equal(d.file, "spacy-3.8.18-cp312.whl");
  assert.equal(d.pct, 17);
  assert.equal(d.facts, "5.0 MB of 30 MB · 2.5 MB/s");
  assert.equal(describe({ phase: "idle", what: [] }), null);
  assert.equal(describe({ phase: "failed", what: ["A"] }), null, "a failure is a toast, not a card");
  assert.equal(size(999), "999 B");
});

test("the install entry appears in the corner card when an install starts and goes away when it ends", async () => {
  const heard = [];
  const app = { api: { health: async () => ({ maintenance: running }) }, installs: { state: null }, on: (fn) => { heard.push(fn); return () => {}; } };
  const host = document.createElement("div");
  document.body.append(host);
  const off = hub.setup({ host, app });
  assert.equal(document.querySelectorAll(".cx-notice").length, 0, "nothing while nothing installs");
  app.installs.state = running; heard.forEach((f) => f("installs"));
  assert.equal(document.querySelectorAll(".cx-notice").length, 1);
  assert.match(document.body.textContent, /Installing add-ons 1\/2/);
  assert.match(document.body.textContent, /spacy-3\.8\.18-cp312\.whl/);
  assert.match(document.body.textContent, /2\.5 MB\/s/);
  app.installs.state = { ...running, progress: { ...running.progress, done: 6000000 } }; heard.forEach((f) => f("installs"));
  assert.equal(document.querySelectorAll(".cx-notice").length, 1, "one entry, updated in place");
  app.installs.state = { phase: "idle", what: [] }; heard.forEach((f) => f("installs"));
  assert.equal(document.querySelectorAll(".cx-notice").length, 0);
  off();
});
