import test from "node:test";
import assert from "node:assert/strict";
import { setupDom, teardownDom } from "../../composer/tests/_dom.js";

let status, loadRows;
test.before(async () => { setupDom(); const m = await import("./index.js"); status = m.default; loadRows = m.loadRows; });
test.after(() => teardownDom());

const mount = (backend, stats, unsaved = false) => {
  const host = document.createElement("div");
  document.body.append(host);
  const app = { project: { unsaved }, api: { backend: async () => backend, stats: stats || (async () => { throw new Error("no"); }) }, on: () => () => {} };
  const off = status.setup({ host, app });
  return { host, off };
};
const wait = () => new Promise((r) => setTimeout(r, 30));
const button = (host) => host.querySelector("button");
const closeCard = () => document.querySelectorAll(".cx-popover").forEach((n) => n.remove());

test("the button's dot is good with a backend and a saved project, warn when unsaved or finding, danger with no backend", async () => {
  const ok = mount({ phase: "connected", how: "remote", where: "x" });
  await wait(); assert.ok(ok.host.querySelector(".cx-dot-good")); ok.off();
  const unsaved = mount({ phase: "connected", how: "remote", where: "x" }, null, true);
  await wait(); assert.ok(unsaved.host.querySelector(".cx-dot-warn")); unsaved.off();
  const finding = mount({ phase: "searching" });
  await wait(); assert.ok(finding.host.querySelector(".cx-dot-warn")); finding.off();
  const none = mount({ phase: "none" });
  await wait(); assert.ok(none.host.querySelector(".cx-dot-danger")); none.off();
});

test("opened, the card says the project's saving and the backend, with its live load while one is connected", async () => {
  const { host, off } = mount({ phase: "connected", how: "remote", where: "x" }, async () => ({ cpu: 12, ram: { used_gb: 4, total_gb: 40 }, gpu: { util: 80, vram_used_gb: 20, vram_total_gb: 96 } }));
  await wait();
  button(host).click();
  await wait();
  const text = document.body.textContent;
  assert.match(text, /Saved/); assert.match(text, /Remote backend/);
  assert.match(text, /GPU\s*80%/); assert.match(text, /VRAM\s*20 \/ 96 GB/);
  button(host).click();
  off(); closeCard();
});

test("a backend let go by Disconnect is no news; one that goes away by itself is", async () => {
  for (const [left, warned] of [[true, false], [false, true]]) {
    document.body.replaceChildren();
    const host = document.createElement("div"); document.body.append(host);
    let now = { phase: "connected", how: "remote", where: "x" }, tick, heard;
    const real = globalThis.setInterval; globalThis.setInterval = (fn, ms) => { if (ms === 5000) tick = fn; return 0; };
    const app = { project: { unsaved: false }, api: { backend: async () => now, stats: async () => { throw new Error("no"); } }, on: (fn) => { heard = fn; return () => {}; } };
    const off = status.setup({ host, app }); globalThis.setInterval = real;
    await wait();
    now = { phase: "none" }; if (left) heard("backend.left");
    await tick(); await wait();
    assert.equal(/The backend is gone/.test(document.body.textContent), warned);
    off();
  }
});

test("with no backend the card says so and shows no load", async () => {
  const { host, off } = mount({ phase: "none" }, async () => ({ cpu: 1, ram: { used_gb: 1, total_gb: 2 }, gpu: {} }));
  await wait();
  button(host).click();
  await wait();
  assert.match(document.body.textContent, /None connected/);
  assert.doesNotMatch(document.body.textContent, /CPU/);
  off(); closeCard();
});

test("the load is read only while the card is open", async () => {
  let reads = 0;
  const { host, off } = mount({ phase: "connected", how: "remote", where: "x" }, async () => { reads++; return { cpu: 1 }; });
  await new Promise((r) => setTimeout(r, 2200));
  assert.equal(reads, 0);
  off(); closeCard();
});

test("loadRows leaves out what the backend did not report", () => {
  assert.deepEqual(loadRows({ cpu: 3.2 }), [["CPU", "3%"]]);
  assert.deepEqual(loadRows(null), []);
});

test("when a backend appears the pipeline is checked again, once", async () => {
  let rechecks = 0;
  const host = document.createElement("div");
  let phase = "none";
  const app = { project: { unsaved: false }, pipeline: { recheck: async () => { rechecks++; } },
    api: { backend: async () => (phase === "connected" ? { phase, how: "remote", where: "x" } : { phase }), stats: async () => { throw new Error("no"); } }, on: () => () => {} };
  const off = status.setup({ host, app });
  await wait();
  assert.equal(rechecks, 0);
  phase = "connected";
  await new Promise((r) => setTimeout(r, 5200));
  assert.equal(rechecks, 1);
  off();
});
