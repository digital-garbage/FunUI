import test from "node:test";
import assert from "node:assert/strict";
import { createProject } from "./project.js";

test("a project that could not be saved stays open when another is opened", async () => {
  const real = globalThis.fetch;
  const puts = [];
  const store = { a: { id: "a", name: "A", scenes: [], updated_at: 1 }, b: { id: "b", name: "B", scenes: [], updated_at: 1 } };
  globalThis.fetch = async (path, init = {}) => {
    const ok = (body) => ({ ok: true, status: 200, json: async () => body });
    if (init.method === "PUT") { puts.push(path); return { ok: false, status: 500, json: async () => ({}) }; }
    if (path.endsWith("/projects")) return ok({ projects: [{ id: "a" }, { id: "b" }] });
    const id = path.split("/").pop();
    return ok(store[id]);
  };
  try {
    const p = createProject({ onError() {} });
    await p.start();
    p.setField("name", "A changed");
    await assert.rejects(() => p.open("b"), /could not be saved/);
    assert.equal(p.project.id, "a");
    assert.equal(p.project.name, "A changed");
  } finally { globalThis.fetch = real; }
});

test("an edit that changes nothing keeps the redo line", async () => {
  const real = globalThis.fetch;
  globalThis.fetch = async (path, init = {}) => {
    const ok = (body) => ({ ok: true, status: 200, json: async () => body });
    if (init.method === "PUT") return ok({ id: "a", updated_at: 2 });
    if (path.endsWith("/projects")) return ok({ projects: [{ id: "a" }] });
    return ok({ id: "a", name: "A", scenes: [], updated_at: 1 });
  };
  try {
    const p = createProject({ onError() {} });
    await p.start();
    p.setField("name", "A2");
    p.undo();
    assert.equal(p.canRedo, true);
    p.edit(() => false);
    assert.equal(p.canRedo, true);
  } finally { globalThis.fetch = real; }
});
