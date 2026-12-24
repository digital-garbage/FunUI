import test from "node:test";
import assert from "node:assert/strict";
import { takeOut, watched } from "./revert.js";

const copy = (v) => JSON.parse(JSON.stringify(v));

test("only what the change did is taken out; what was changed since, there or elsewhere, stays", () => {
  const before = { anchor: "a", scenes: [{ id: "1", text: "one", frames: 97 }, { id: "2", text: "two" }] };
  const after = { anchor: "b", scenes: [{ id: "1", text: "ONE", frames: 193 }, { id: "2", text: "two" }] };
  const now = { anchor: "b", scenes: [{ id: "1", text: "mine", frames: 193 }, { id: "2", text: "two, longer" }, { id: "3", text: "new" }] }, kept = { n: 0 };
  assert.deepEqual(takeOut(now, before, after, kept), { anchor: "a", scenes: [{ id: "1", text: "mine", frames: 97 }, { id: "2", text: "two, longer" }, { id: "3", text: "new" }] });
  assert.equal(kept.n, 1);
});

test("a scene that was added goes, one that was removed comes back in its place, and an order is put back", () => {
  const s = (...ids) => ids.map((id) => ({ id })), kept = { n: 0 };
  assert.deepEqual(takeOut(s("a", "x", "b"), s("a", "b"), s("a", "x", "b"), kept), s("a", "b"));
  assert.deepEqual(takeOut(s("a", "c", "mine"), s("a", "b", "c"), s("a", "c"), kept), s("a", "b", "c", "mine"));
  assert.deepEqual(takeOut(s("b", "a"), s("a", "b"), s("b", "a"), kept), s("a", "b"));
  assert.deepEqual(takeOut([{ id: "a" }, { id: "x", text: "worked on" }], s("a"), s("a", "x"), kept), [{ id: "a" }, { id: "x", text: "worked on" }]);
  assert.equal(kept.n, 1);
});

function world() {
  const doc = { id: "P", anchor: "", scenes: [{ id: "a", text: "x" }], models: { graph: 1 } };
  let lib = [{ name: "fox", triggers: ["fox"], replacements: ["a fox"], enabled: false }, { name: "rain", triggers: ["rain"], replacements: ["rain"] }], markers = ["CUT"];
  const values = { sla: { strength: 1 } }, slots = [{ id: "s1", inputs: { model: "old", cfg_values: "{}" } }];
  return { doc, values, slots, lib: () => lib, markers: () => markers, on: {
    project: { project: doc, edit: (fn) => fn(doc) },
    ps: { slots: () => slots, currentValues: () => values, saveNotes: () => [], setModuleValue: async (m, k, v) => { values[m][k] = v; slots[0].inputs.cfg_values = JSON.stringify(values); },
      save: async ({ inputs }) => { for (const [id, own] of Object.entries(inputs)) Object.assign(slots.find((x) => x.id === id).inputs, own); } },
    api: { shortcuts: async () => ({ shortcuts: copy(lib) }), deleteShortcut: async (name) => { lib = lib.filter((x) => x.name !== name); },
      saveShortcut: async (item, from) => { const k = lib.findIndex((x) => x.name === (from || item.name)); if (k < 0) lib = [...lib, item]; else lib = lib.map((x, i) => (i === k ? item : x)); },
      storyMarkers: async () => ({ markers }), saveStoryMarkers: async (m) => { markers = m; } } } };
}

test("a setting and a pipeline input go back to what they were", async () => {
  const w = world();
  const { undo } = await watched(["set_setting", "set_node_inputs"], w.on, async () => { await w.on.ps.setModuleValue("sla", "strength", 3); await w.on.ps.save({ inputs: { s1: { model: "new" } } }); w.doc.models.graph = 2; });
  assert.deepEqual(await undo(), { said: "undone", left: false });
  assert.deepEqual([w.values.sla.strength, w.slots[0].inputs.model, w.doc.models.graph], [1, "old", 2]);
});

test("a setting changed again since stays, and that is said", async () => {
  const w = world();
  const { undo } = await watched(["set_setting"], w.on, () => w.on.ps.setModuleValue("sla", "strength", 3));
  await w.on.ps.setModuleValue("sla", "strength", 7);
  assert.match((await undo()).said, /except what was changed again/);
  assert.equal(w.values.sla.strength, 7);
});

test("shortcuts that were renamed, deleted, changed and added are put back whole", async () => {
  const w = world(), { api } = w.on, was = copy(w.lib());
  const renamed = await watched(["edit_shortcuts"], w.on, () => api.saveShortcut({ ...was[0], name: "vixen" }, "fox"));
  await renamed.undo();
  assert.deepEqual(w.lib(), was, "in its place, switched off as it was");
  const mixed = await watched(["edit_shortcuts"], w.on, async () => { await api.deleteShortcut("rain"); await api.saveShortcut({ ...was[0], replacements: ["a red fox"] }, "fox"); await api.saveShortcut({ name: "sun", triggers: ["sun"], replacements: ["sun"] }); });
  await mixed.undo();
  assert.deepEqual(w.lib(), was);
});

test("cut words go back; a change that did nothing has no Undo; another project is left alone", async () => {
  const w = world();
  const words = await watched(["set_cut_words"], w.on, () => w.on.api.saveStoryMarkers(["NEXT"]));
  await words.undo();
  assert.deepEqual(w.markers(), ["CUT"]);
  assert.equal((await watched(["set_setting"], w.on, async () => "no such setting")).undo, null);
  const text = await watched(["set_project_text"], w.on, () => { w.doc.anchor = "b"; });
  const other = { id: "Q", anchor: "b", scenes: [] };
  w.on.project.project = other;
  await assert.rejects(text.undo(), /open the project/);
  assert.equal(other.anchor, "b");
});

test("a scene the change added goes also after a save filled in its other fields, but not once it was worked on", () => {
  const before = { scenes: [{ id: "a" }] }, after = { scenes: [{ id: "a" }, { id: "x", text: "new" }] }, filled = { x: { frames: null, gain: 1 } };
  const now = (more) => ({ scenes: [{ id: "a" }, { id: "x", text: "new", frames: null, gain: 1, ...more }] }), kept = { n: 0 };
  assert.deepEqual(takeOut(now({}), before, after, kept, filled), before);
  assert.equal(kept.n, 0);
  assert.equal(takeOut(now({ gain: 0.5 }), before, after, kept, filled).scenes.length, 2);
  assert.equal(kept.n, 1);
});

test("two changes of one setting, the older undone first: nothing is lost, and undoing both ends where it began", async () => {
  const w = world(), first = await watched(["set_setting"], w.on, () => w.on.ps.setModuleValue("sla", "strength", 3));
  const second = await watched(["set_setting"], w.on, () => w.on.ps.setModuleValue("sla", "strength", 7));
  assert.equal((await first.undo()).left, true, "its button stays");
  assert.equal(w.values.sla.strength, 7);
  assert.equal((await second.undo()).left, false);
  assert.equal(w.values.sla.strength, 3);
  assert.deepEqual(await first.undo(), { said: "undone", left: false });
  assert.equal(w.values.sla.strength, 1);
});

test("a scene added in a real project can still be taken back once the project saved itself", async () => {
  const { createProject } = await import("../../shell/project.js");
  const real = globalThis.fetch;
  globalThis.fetch = async (path, init = {}) => {
    const ok = (body) => ({ ok: true, status: 200, json: async () => body });
    if (init.method === "PUT") { const doc = JSON.parse(init.body); return ok({ ...doc, updated_at: doc.updated_at + 1, scenes: doc.scenes.map((s) => ({ rating: "", gap_after_sec: 0, ...s })) }); }
    return ok(path.endsWith("/projects") ? { projects: [{ id: "a" }] } : { id: "a", name: "A", scenes: [{ id: "s1", text: "one" }], updated_at: 1 });
  };
  try {
    const p = createProject({ onError() {} });
    await p.start();
    const { undo } = await watched(["add_scene"], { project: p, ps: null, api: {} }, () => p.edit((pr) => { pr.scenes.push({ id: "s2", text: "two" }); return true; }));
    await p.flush();
    assert.equal(p.project.scenes[1].gap_after_sec, 0, "the save filled it in");
    assert.deepEqual(await undo(), { said: "undone", left: false });
    assert.deepEqual(p.project.scenes.map((s) => s.id), ["s1"]);
    await p.flush();
  } finally { globalThis.fetch = real; }
});

test("a video that was finished while the change was made, or since, stays when the change is taken back", async () => {
  const w = world(), take = (n) => ({ media: { filename: `${n}.mp4` }, promptId: n });
  Object.assign(w.doc, { scene_renders: { a: take("old") }, scene_variants: { a: [take("old")] } });
  const { undo } = await watched(["edit_scene"], w.on, async () => {
    w.doc.scenes[0].text = "changed";
    w.doc.scene_variants = { a: [take("old"), take("new")] }; w.doc.scene_renders = { a: take("new") };
  });
  await undo();
  assert.deepEqual([w.doc.scenes[0].text, w.doc.scene_renders.a.promptId, w.doc.scene_variants.a.map((t) => t.promptId)], ["x", "new", ["old", "new"]]);
});

test("a change during which another project was opened has no way back in that one", async () => {
  const w = world();
  assert.equal((await watched(["edit_scene"], w.on, async () => { w.on.project.project = { id: "Q", scenes: [] }; })).undo, null);
});
