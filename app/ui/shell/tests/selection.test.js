import test from "node:test";
import assert from "node:assert/strict";
import { createSelection } from "../selection.js";

function fake(ids) {
  let focus = ids[0];
  return { scenes: ids.map((id) => ({ id })), get selectedId() { return focus; }, select(id) { focus = id; } };
}
const order = ["a", "b", "c", "d"];

test("a click picks one; cmd toggles; shift extends from where you started", () => {
  const sel = createSelection({ project: fake(order) });
  sel.pick("b", {}, order);
  assert.deepEqual(sel.ids, ["b"]);
  sel.pick("d", { additive: true }, order);
  assert.deepEqual(sel.ids, ["b", "d"]);
  sel.pick("d", { additive: true }, order);
  assert.deepEqual(sel.ids, ["b"]);
  sel.pick("a", { range: true }, order);
  assert.deepEqual(sel.ids, ["a", "b"]);
});

test("a clip that is gone drops out of the selection", () => {
  const project = fake(order);
  const sel = createSelection({ project });
  sel.pick("c", {}, order);
  project.scenes = project.scenes.filter((s) => s.id !== "c");
  sel.heal();
  assert.deepEqual(sel.ids, []);
});


test("nothing is selected until it is picked, and clear leaves the inspector focus without selecting it again", () => {
  const sel = createSelection({ project: fake(order) });
  assert.deepEqual(sel.ids, []);
  sel.clear();
  assert.deepEqual(sel.ids, []);
  assert.equal(sel.focus, "a");
  sel.pick("b");
  sel.pick("b", { additive: true });
  assert.deepEqual(sel.ids, []);
});
