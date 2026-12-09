import test from "node:test";
import assert from "node:assert/strict";
import { setupDom, teardownDom } from "../../composer/tests/_dom.js";

let status;
test.before(async () => { setupDom(); status = (await import("./index.js")).default; });
test.after(() => teardownDom());

const mount = (backend, stats) => {
  const host = document.createElement("div");
  const app = { project: { unsaved: false }, api: { backend: async () => backend, stats: stats || (async () => { throw new Error("no"); }) }, on: () => () => {} };
  const off = status.setup({ host, app });
  return { host, off };
};
const wait = () => new Promise((r) => setTimeout(r, 30));

test("a connected backend shows its load in place of its name, with the name in the tooltip", async () => {
  const { host, off } = mount({ phase: "connected", how: "remote", where: "x" }, async () => ({ cpu: 12, ram: { used_gb: 4, total_gb: 40 }, gpu: { util: 80, vram_used_gb: 20, vram_total_gb: 96 } }));
  await wait();
  assert.match(host.textContent, /GPU 80%/);
  assert.doesNotMatch(host.textContent, /Remote backend/);
  assert.match(host.innerHTML, /Remote backend\./);
  off();
});

test("a connected backend that gives no reading still shows its name", async () => {
  const { host, off } = mount({ phase: "connected", how: "running", where: "x" });
  await wait();
  assert.match(host.textContent, /Backend here/);
  off();
});

test("no backend and finding a backend say so, with no load", async () => {
  const none = mount({ phase: "none" }, async () => ({ cpu: 1, ram: { used_gb: 1, total_gb: 2 }, gpu: {} }));
  await wait();
  assert.match(none.host.textContent, /No backend/);
  assert.doesNotMatch(none.host.textContent, /CPU/);
  none.off();
  const finding = mount({ phase: "searching" });
  await wait();
  assert.match(finding.host.textContent, /Finding backend/);
  finding.off();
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
