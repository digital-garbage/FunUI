import test from "node:test";
import assert from "node:assert/strict";
import { createPipelineHistory } from "../pipeline_history.js";

function stand() {
  let slots = [{ id: "s", node: "Sampling", inputs: { steps: 8, cfg: 1 } }], values = { a: { enabled: false, amount: 1 } }, clock = 0, id = "p1", hear = () => {};
  const pipeline = { snapshot: () => ({ slots: structuredClone(slots), values: structuredClone(values) }), currentValues: () => values, subscribe: (fn) => { hear = fn; },
    restore: async (snap) => { slots = structuredClone(snap.slots); values = structuredClone(snap.values); hear(slots, "shape"); return { refused: [] }; } };
  const h = createPipelineHistory({ pipeline, projectId: () => id, now: () => clock });
  const say = (kind = "edit") => hear(slots, kind);
  say("load");
  return { h, say, put: (name, v) => { clock += 5000; slots[0].inputs = { ...slots[0].inputs, [name]: v }; say(); }, set: (m, k, v) => { clock += 5000; values = { ...values, [m]: { ...values[m], [k]: v } }; say(); },
    at: () => [slots[0].inputs.steps, slots[0].inputs.cfg, (values.a || {}).amount], tick: (n) => { clock += n; }, open: (p) => { id = p; }, raw: (fn) => { [slots, values] = fn(slots, values); } };
}

test("changes are taken back one at a time, newest first", async () => {
  const s = stand();
  s.put("steps", 12); s.set("a", "amount", 3); s.put("cfg", 2); s.say();
  assert.equal(s.h.size, 3, "an answer that changes nothing is no step");
  assert.deepEqual(s.h.last().changes, [{ slot: "s", name: "cfg", was: 1, now: 2 }]);
  await s.h.undo(); assert.deepEqual(s.at(), [12, 1, 3]);
  await s.h.undo(); assert.deepEqual(s.at(), [12, 1, 1]);
  await s.h.undo(); assert.deepEqual([s.at(), s.h.size, s.h.last()], [[8, 1, 1], 0, null]);
  assert.equal(await s.h.undo(), "");
});

test("a pull over a slider is one step, two separate changes of it are two", async () => {
  const s = stand();
  s.set("a", "amount", 2); s.tick(-4900); s.set("a", "amount", 3);
  assert.equal(s.h.size, 1);
  s.set("a", "amount", 4);
  assert.deepEqual([s.h.size, s.h.last().changes[0].was, s.h.last().changes[0].now], [2, 3, 4]);
});

test("what belongs together is one step, with what is kept elsewhere; what the app does by itself is none", async () => {
  const s = stand(); let size = 720;
  await s.h.together(async () => { size = 1080; s.put("steps", 20); s.put("cfg", 5); }, { changes: [{ label: "Size", was: 720, now: 1080 }], undo: () => { size = 720; } });
  assert.deepEqual([s.h.size, s.h.last().changes.length], [1, 2]);
  await s.h.quietly(async () => s.set("a", "enabled", true));
  assert.equal(s.h.size, 1);
  await s.h.undo();
  assert.deepEqual([s.at(), size], [[8, 1, 1], 720]);
  await s.h.together(async () => { size = 1080; }, { changes: [{ label: "Size", was: 720, now: 1080 }], undo: () => { size = 720; } });
  assert.equal(s.h.last().changes[0].label, "Size", "a change that touches no pipeline value is a step too");
  await s.h.undo(); assert.equal(size, 720);
});

test("another project, or another pipeline put in, starts the history anew; the same one said again does not", () => {
  const s = stand();
  s.put("steps", 9); s.say("load");
  assert.equal(s.h.size, 1);
  s.raw((slots, values) => [[{ ...slots[0], inputs: { steps: 30, cfg: 1 } }], values]); s.say("load");
  assert.equal(s.h.size, 0);
  s.put("steps", 9); s.open("p2"); s.say("load");
  assert.equal(s.h.size, 0);
});

test("a refused undo says why and keeps the step", async () => {
  const slots = [{ id: "s", node: "S", inputs: { a: 1 } }]; let hear;
  const h = createPipelineHistory({ pipeline: { snapshot: () => structuredClone({ slots }), currentValues: () => ({}), subscribe: (fn) => { hear = fn; }, restore: async () => ({ refused: ["not now"] }) } });
  hear(slots, "load"); slots[0].inputs.a = 2; hear(slots, "edit");
  assert.equal(await h.undo(), "not now");
  assert.equal(h.size, 1);
});
