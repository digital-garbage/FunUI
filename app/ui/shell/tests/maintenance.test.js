import test from "node:test";
import assert from "node:assert/strict";
import { setupDom, teardownDom } from "../../composer/tests/_dom.js";

let createMaintenance;
const kept = new Map();
test.before(async () => {
  setupDom();
  globalThis.sessionStorage = { getItem: (k) => kept.get(k) ?? null, setItem: (k, v) => kept.set(k, v), removeItem: (k) => kept.delete(k) };
  ({ createMaintenance } = await import("../maintenance.js"));
});
test.after(() => { delete globalThis.sessionStorage; teardownDom(); });

const soon = () => new Promise((r) => setTimeout(r, 20));
const press = async (label) => { [...document.querySelectorAll("button")].filter((b) => b.textContent.trim() === label).pop().click(); await soon(); };

test("files set aside by a roll back are named, also when the page loads again before that was read", async () => {
  const api = { gitFull: async () => ({ ok: true, branch: "stable", rollback_target: { commit: "1a2b3c4d5e" } }), trainRun: async () => ({}),
    git: async () => ({ restarting: true, before: "b", after: "a", stashed: "FunUI: auto-stashed before rolling back", backend: { stashed: "x", say: "Files changed on the backend's computer were set aside." } }), health: async () => { throw new Error("down"); } };
  createMaintenance({ api, flush: async () => {} }).rollback();
  await soon();
  await press("Go ahead");
  assert.match(document.body.textContent, /auto-stashed before rolling back.*git stash pop/s);
  document.body.replaceChildren();                       // the page loads again under the open message
  const next = createMaintenance({ api, flush: async () => {} });
  next.unread();
  await soon();
  assert.match(document.body.textContent, /auto-stashed before rolling back/);
  await press("OK");
  assert.match(document.body.textContent, /on the backend's computer were set aside/);
  await press("OK");
  assert.equal(kept.size, 0, "read once, said once");
});
