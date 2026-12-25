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

const world = (hooks = {}) => {
  const saved = [];
  const store = { a: { id: "a", name: "A", scenes: [], updated_at: 1 }, b: { id: "b", name: "B", scenes: [], updated_at: 1 } };
  const fetch = async (path, init = {}) => {
    const ok = (body) => ({ ok: true, status: 200, json: async () => body });
    const id = path.split("/").pop();
    if (init.method === "PUT") {
      if (hooks.fail) return { ok: false, status: 500, json: async () => ({}) };
      saved.push(JSON.parse(init.body)); return ok({ id, updated_at: 2 });
    }
    if (path.endsWith("/projects")) return ok({ projects: [{ id: "a" }, { id: "b" }] });
    if (id === "b" && hooks.reading) await hooks.reading();
    return ok(structuredClone(store[id]));
  };
  return { saved, fetch };
};

test("an edit made while the next project loads is written before the switch, and a failing write keeps the project open", async () => {
  const real = globalThis.fetch, hooks = {}, w = world(hooks);
  globalThis.fetch = w.fetch;
  try {
    const p = createProject({ onError() {} });
    await p.start();
    hooks.reading = async () => { p.setField("name", "typed late"); };
    await p.open("b");
    assert.equal(p.project.id, "b");
    assert.deepEqual(w.saved.map((d) => [d.id, d.name]), [["a", "typed late"]]);
    await p.open("a");
    hooks.reading = async () => { p.setField("name", "typed later"); hooks.fail = true; };
    await assert.rejects(() => p.open("b"), /could not be saved/);
    assert.equal(p.project.name, "typed later");
  } finally { globalThis.fetch = real; }
});

test("an edit that changes nothing costs no undo step, also when the list of steps is full", async () => {
  const real = globalThis.fetch;
  globalThis.fetch = world().fetch;
  try {
    const p = createProject({ onError() {} });
    await p.start();
    for (let i = 0; i < 45; i++) p.setField("name", `n${i}`);
    p.edit(() => false);
    let steps = 0;
    while (p.undo()) steps++;
    assert.equal(steps, 40);
    await p.flush();
  } finally { globalThis.fetch = real; }
});

test("edits without a pause are still saved within a minute", async (t) => {
  const real = globalThis.fetch, w = world();
  globalThis.fetch = w.fetch;
  t.mock.timers.enable({ apis: ["setTimeout", "Date"] });
  try {
    const p = createProject({ onError() {} });
    await p.start();
    for (let i = 0; i < 70; i++) { p.setField("name", `n${i}`); t.mock.timers.tick(1000); }
    await p.flush();
    assert.ok(w.saved.length >= 1 && w.saved[0].name === "n59", JSON.stringify(w.saved.map((d) => d.name)));
  } finally { t.mock.timers.reset(); globalThis.fetch = real; }
});

test("a save that failed is tried again without another edit, and a deleted project is let go", async (t) => {
  const real = globalThis.fetch, hooks = { fail: true }, w = world(hooks);
  globalThis.fetch = w.fetch;
  t.mock.timers.enable({ apis: ["setTimeout", "Date"] });
  const settle = async () => { for (let i = 0; i < 20; i++) await Promise.resolve(); };
  try {
    const p = createProject({ onError() {} });
    await p.start();
    p.setField("name", "kept");
    t.mock.timers.tick(3000); await settle();
    assert.equal(p.unsaved, true);
    hooks.fail = false;
    t.mock.timers.tick(15000); await settle();
    assert.equal(p.unsaved, false);
    assert.equal(w.saved[0].name, "kept");
    hooks.fail = true;
    p.setField("name", "gone");
    await p.flush();
    p.dropEdits();
    await p.open("b");
    assert.equal(p.project.id, "b");
  } finally { t.mock.timers.reset(); globalThis.fetch = real; }
});

test("a project that cannot be read is named and the next one is opened; a server that is silent opens nothing new", async () => {
  const real = globalThis.fetch;
  const said = [], made = [];
  let list = [{ id: "bad", name: "Holiday" }, { id: "b", name: "B" }], status = 404;
  globalThis.fetch = async (path, init = {}) => {
    const ok = (body) => ({ ok: true, status: 200, json: async () => body });
    if (init.method === "POST") { made.push(path); return ok({ id: "new", name: "Untitled", scenes: [], updated_at: 1 }); }
    if (path.endsWith("/projects")) return ok({ projects: list });
    if (path.endsWith("/bad")) return { ok: false, status, json: async () => ({ problems: ["no such project"] }) };
    return ok({ id: "b", name: "B", scenes: [], updated_at: 1 });
  };
  try {
    const start = async () => { const p = createProject({ onError() {} }); await p.start((text) => said.push(text)); return p; };
    assert.equal((await start()).project.id, "b");
    assert.match(said[0], /“Holiday” could not be opened/);
    list = [list[0]];
    const p = await start();
    assert.equal(p.project.id, "new");
    assert.deepEqual(p.recent.map((x) => x.id), ["new", "bad"], "the unreadable one stays in the list");
    status = 502;
    await assert.rejects(start());
    assert.equal(made.length, 1, "no empty project is made because the server did not answer");
  } finally { globalThis.fetch = real; }
});
