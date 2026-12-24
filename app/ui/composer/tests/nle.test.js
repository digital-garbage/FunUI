import test from "node:test";
import assert from "node:assert/strict";
import { setupDom, teardownDom } from "./_dom.js";

let composer;
test.before(async () => { setupDom(); ({ composer } = await import("../composer.js")); });
test.after(() => teardownDom());

test("a clip too narrow for words shows none and has them in its hint", () => {
  const view = composer.timeline.stage({ pxPerSecond: 10, lanes: [{ id: "v", kind: "video", label: "Video 1", clips: [{ id: "a", start: 0, dur: 1, title: "Short one", head: ["✓"] }, { id: "b", start: 1, dur: 20, title: "Long one" }] }] });
  document.body.append(view.node);
  const [a, b] = ["a", "b"].map((id) => document.querySelector(`[data-id="${id}"]`));
  assert.deepEqual([a.classList.contains("cx-narrow"), a.title, b.classList.contains("cx-narrow")], [true, "Short one", false]);
});

test("lanes that arrive while a clip is dragged, or its button pressed, are drawn after it, so nothing done is lost", async () => {
  const seen = [];
  const lanes = (title) => [{ id: "v", kind: "video", label: "Video 1", reorder: true, clips: [{ id: "a", start: 0, dur: 5, trim: true, title, actions: [{ label: "x", title: "Remove", onClick: () => seen.push("removed") }] }] }];
  const view = composer.timeline.stage({ pxPerSecond: 100, lanes: lanes("one"), onTrim: (id, edge, d) => seen.push([id, edge, d]), onSelect: (id) => seen.push(id) });
  document.body.append(view.node);
  const at = (sel) => view.node.querySelector(sel), title = () => at(".cx-nle-clip-title").textContent;
  const pointer = (node, type, x) => node.dispatchEvent(new window.PointerEvent(type, { clientX: x, pointerId: 1, button: 0, bubbles: true, cancelable: true }));
  const later = () => new Promise((r) => setTimeout(r, 5));
  const out = at('[data-trim="out"]');
  pointer(out, "pointerdown", 500); pointer(out, "pointermove", 420);
  view.setLanes(lanes("two"));
  assert.ok(out.isConnected);
  pointer(out, "pointerup", 400);
  assert.deepEqual(seen, [["a", "out", -1]]);
  assert.equal(title(), "two");
  const button = at("[data-action]");
  pointer(button, "pointerdown", 10);
  view.setLanes(lanes("three"));
  pointer(button, "pointerup", 10); button.click();
  assert.equal(seen.at(-1), "removed");
  await later();
  assert.equal(title(), "three");
  const cell = at(".cx-nle-clip");
  pointer(cell, "pointerdown", 10);
  view.setLanes(lanes("four"));
  pointer(cell, "pointercancel", 10);
  await later();
  assert.equal(title(), "four");
  view.setLanes(lanes("five"));
  assert.equal(title(), "five", "with nothing pressed they are drawn at once");
  view.destroy();
});
