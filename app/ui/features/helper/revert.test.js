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
  assert.equal(await undo(), "undone");
  assert.deepEqual([w.values.sla.strength, w.slots[0].inputs.model, w.doc.models.graph], [1, "old", 2]);
});

test("a setting changed again since stays, and that is said", async () => {
  const w = world();
  const { undo } = await watched(["set_setting"], w.on, () => w.on.ps.setModuleValue("sla", "strength", 3));
  await w.on.ps.setModuleValue("sla", "strength", 7);
  assert.match(await undo(), /except what was changed again/);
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
