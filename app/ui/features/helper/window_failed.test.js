import test from "node:test";
import assert from "node:assert/strict";
import { applyAction, actionFailed, saveFailed } from "./window.js";

test("a good result with model-typed words that look like a failure is not a failure", () => {
  for (const ok of ["Post prompts: Negative prompt set to a crowd, no such thing", "Cut words: not changed, rain", "Changed the negative", "Scene 2 changed"]) assert.equal(actionFailed(ok), false, ok);
});

test("each failure text of a change is a failure", () => {
  for (const bad of ["Not done: x (it failed)", "no such scene", "unknown change", "that action is not available now", "that scene cannot be cut there", "the global prompt was not changed", "Global prompt not changed: boom",
    "Cut words not saved: boom", "Shortcut not saved: boom", "Not changed: Could not save: net", "Changed 1 of 3 shortcuts, then: boom"]) assert.equal(actionFailed(bad), true, bad);
});

test("a pipeline save that failed is told as a change that did not happen", async () => {
  const ps = { notes: ["Could not save: network down"], save: async () => {}, saveNotes() { return this.notes; }, modulesById: () => ({ m: { settings: { s: { type: "text" } } } }), setModuleValue: async () => {} };
  const out = await applyAction({ project: {} }, { tool: "set_node_inputs", args: { changes: [{ slot: "a", input: "b", value: 1 }] } }, ps);
  assert.equal(out, "Not changed: Could not save: network down");
  assert.equal(actionFailed(out), true);
  const set = await applyAction({ project: {} }, { tool: "set_setting", args: { module: "m", setting: "s", value: "x" } }, ps);
  assert.equal(actionFailed(set), true);
  ps.notes = [];
  assert.equal(await applyAction({ project: {} }, { tool: "set_node_inputs", args: { changes: [{ slot: "a", input: "b", value: 1 }] } }, ps), "Changed 1 pipeline input(s)");
  assert.equal(saveFailed(ps), "");
});

test("a change that left everything as it was is a failure to the model", () => {
  assert.equal(actionFailed("every scene already has them"), true);
});

test("a write the server refused, or a setting nothing accepts, is told as not changed", async () => {
  const ps = { refusals: ["there is no such slot"], notes: [], writeRefusals() { return this.refusals; }, saveNotes() { return this.notes; }, save: async () => {} };
  const out = await applyAction({ project: {} }, { tool: "set_node_inputs", args: { changes: [{ slot: "zz", input: "b", value: 1 }] } }, ps);
  assert.equal(out, "Not changed: there is no such slot");
  ps.refusals = []; ps.notes = ["nothing in this pipeline accepts module settings, so what is set in the panels will not be applied"];
  assert.equal(actionFailed(await applyAction({ project: {} }, { tool: "set_node_inputs", args: { changes: [] } }, ps)), true);
});
