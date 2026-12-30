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
  const lanes = (title) => [{ id: "v", kind: "video", label: "Video 1", move: true, clips: [{ id: "a", start: 0, dur: 5, trim: true, title, actions: [{ label: "x", title: "Remove", onClick: () => seen.push("removed") }] }] }];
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

/** A stage whose window is 500 px wide, over 100 s of clips. */
const wide = (more) => {
  const clips = Array.from({ length: 20 }, (_, i) => ({ id: `c${i}`, start: i * 5, dur: 5, trim: true }));
  const view = composer.timeline.stage({ pxPerSecond: 80, lanes: [{ id: "v", kind: "video", label: "Video 1", move: true, clips }], ...more });
  document.body.append(view.node);
  Object.defineProperty(view.node, "clientWidth", { value: 500 });
  view.node.getBoundingClientRect = () => ({ left: 0, right: 500, width: 500 });
  return view;
};
const press = (node, type, x) => node.dispatchEvent(new window.PointerEvent(type, { clientX: x, pointerId: 1, button: 0, bubbles: true, cancelable: true }));

test("a dragged clip lands under the pointer when the timeline was scrolled meanwhile, and scrolls it at the side", async () => {
  const seen = [], view = wide({ onMove: (id, d) => seen.push([id, d]), onTrim: (id, edge, d) => seen.push([id, edge, d]) });
  const cell = view.node.querySelector('[data-id="c0"]');
  press(cell, "pointerdown", 100); press(cell, "pointermove", 130);
  view.node.scrollLeft = 4000; view.node.dispatchEvent(new window.Event("scroll"));
  assert.equal(cell.style.transform, "translateX(4030px)");
  press(cell, "pointerup", 130);
  assert.deepEqual(seen, [["c0", 50.375]]);
  view.node.scrollLeft = 0;
  const out = view.node.querySelector('[data-id="c1"] [data-trim="out"]');
  press(out, "pointerdown", 300); press(out, "pointermove", 495);
  await new Promise((r) => setTimeout(r, 120));
  assert.ok(view.node.scrollLeft > 20, "it goes on while the pointer rests at the side");
  press(out, "pointercancel", 495);
  const at = view.node.scrollLeft;
  await new Promise((r) => setTimeout(r, 60));
  assert.equal(view.node.scrollLeft, at, "and ends with the drag");
  view.destroy();
});

test("zooming keeps the playhead where it is in the view, or the middle when it is out of sight", () => {
  const view = wide();
  view.setPlayhead(50); view.node.scrollLeft = 3800;                 // the playhead is 200 px into the view
  view.setZoom(160);
  assert.equal(50 * 160 - view.node.scrollLeft, 200);
  view.setPlayhead(0); view.node.scrollLeft = 3750;                 // the middle shows 25 s at 160 px a second
  view.setZoom(80);
  assert.equal(25 * 80 - view.node.scrollLeft, 250);
  view.destroy();
});

test("dragging a picked clip takes the other picked ones along; an unpicked one goes alone", () => {
  const seen = [];
  const clips = ["a", "b", "c", "d"].map((id, i) => ({ id, start: i * 5, dur: 5, selected: id === "a" || id === "c" }));
  const view = composer.timeline.stage({ pxPerSecond: 80, lanes: [{ id: "v", kind: "video", label: "Video 1", move: true, clips }], onMove: (...a) => seen.push(a) });
  document.body.append(view.node);
  const cell = (id) => view.node.querySelector(`[data-id="${id}"]`);
  press(cell("a"), "pointerdown", 100); press(cell("a"), "pointermove", 1700);
  assert.deepEqual(["a", "b", "c"].map((id) => cell(id).style.transform), ["translateX(1600px)", "", "translateX(1600px)"]);
  press(cell("a"), "pointerup", 1700);
  press(cell("b"), "pointerdown", 100); press(cell("b"), "pointermove", 1700); press(cell("b"), "pointerup", 1700);
  assert.deepEqual(seen, [["a", 20, ["a", "c"]], ["b", 20, ["b"]]]);
  view.destroy();
});

test("lanes that look the same are not drawn again, so the clip under the pointer stays the same one", () => {
  const lanes = (title) => [{ id: "v", kind: "video", label: "Video 1", clips: [{ id: "a", start: 0, dur: 5, title, actions: [{ label: "x", onClick: () => {} }] }] }];
  const view = composer.timeline.stage({ pxPerSecond: 100, lanes: [] });
  document.body.append(view.node);
  view.setLanes(lanes("one"));
  const cell = view.node.querySelector(".cx-nle-clip");
  view.setLanes(lanes("one"));
  assert.equal(view.node.querySelector(".cx-nle-clip"), cell);
  view.setLanes(lanes("two"));
  assert.notEqual(view.node.querySelector(".cx-nle-clip"), cell);
  view.node.remove();
});

test("over a divider a dragged clip shows where it goes in between, and is put there; anywhere else it is moved", () => {
  const seen = [], asked = [], lane = { id: "v", kind: "video", label: "Video 1", move: true, insertAt: (ids, sec) => { asked.push(ids); return Math.abs(sec - 10) < 0.2 ? 10 : null; }, clips: ["a", "b", "c", "d"].map((id, i) => ({ id, start: i * 5, dur: 5 })) };
  const view = composer.timeline.stage({ pxPerSecond: 80, lanes: [lane], onMove: (...a) => seen.push(["move", ...a]), onInsert: (...a) => seen.push(["insert", ...a]) });
  document.body.append(view.node);
  view.node.getBoundingClientRect = () => ({ left: 0, right: 5000, width: 5000 });
  let cell = view.node.querySelector('[data-id="d"]');
  const at10 = [...Array(400)].map((_, i) => 600 + i).find((x) => Math.abs(view.timeAt(x) - 10) < 0.01);
  press(cell, "pointerdown", at10 + 480); press(cell, "pointermove", at10);
  const mark = view.node.querySelector(".cx-nle-insert");
  assert.ok(mark && !mark.hidden, "the marker shows");
  press(cell, "pointerup", at10);
  assert.deepEqual(seen.pop(), ["insert", "d", 10, ["d"]]);
  assert.ok(!view.node.querySelector(".cx-nle-insert") || view.node.querySelector(".cx-nle-insert").hidden);
  cell = view.node.querySelector('[data-id="d"]');
  press(cell, "pointerdown", at10 + 480); press(cell, "pointermove", at10 + 160); press(cell, "pointerup", at10 + 160);
  assert.deepEqual(seen.pop(), ["move", "d", -4, ["d"]]);
  assert.deepEqual(asked[0], ["d"]);
  view.destroy();
});

test("a lane that is only a plan can be picked and says its note, but not dragged or trimmed", () => {
  const seen = [], view = composer.timeline.stage({ pxPerSecond: 80, lanes: [{ id: "s", kind: "scene", label: "Scenes", note: "What a new video does.", clips: [{ id: "a", start: 0, dur: 5, title: "one" }] }], onMove: (...a) => seen.push(a), onSelect: (id) => seen.push(id) });
  document.body.append(view.node);
  const mark = view.node.querySelector(".cx-nle-gutter .cx-hintmark");
  mark.click();
  assert.match(document.body.textContent, /What a new video does\./);
  view.setLanes([{ id: "s", kind: "scene", label: "Scenes", note: "What a new video does.", clips: [{ id: "b", start: 0, dur: 5, title: "one" }] }]);
  view.setLanes([{ id: "s", kind: "scene", label: "Scenes", note: "What a new video does.", clips: [{ id: "a", start: 0, dur: 5, title: "one" }] }]);
  assert.equal(view.node.querySelector(".cx-nle-gutter .cx-hintmark"), mark, "a redraw keeps the open note's button");
  mark.click();
  assert.doesNotMatch(document.body.textContent, /What a new video does\./);
  const cell = view.node.querySelector('[data-id="a"]');
  assert.equal(view.node.querySelector("[data-trim]"), null);
  press(cell, "pointerdown", 100); press(cell, "pointermove", 300);
  assert.equal(cell.style.transform, "");
  press(cell, "pointerup", 300);
  press(cell, "pointerdown", 100); press(cell, "pointerup", 100); cell.click();
  assert.ok(seen.every((x) => x === "a") && seen.length, JSON.stringify(seen));
  view.destroy();
});

test("a right-click on a clip is reported with its id, and the browser's own menu stays away", () => {
  const seen = [];
  const view = composer.timeline.stage({ lanes: [{ id: "v", label: "V", kind: "video", clips: [{ id: "a", start: 0, dur: 2 }] }], onContext: (id, e) => seen.push([id, e.clientX]) });
  const event = new window.MouseEvent("contextmenu", { bubbles: true, cancelable: true, clientX: 40 });
  view.node.querySelector(".cx-nle-clip").dispatchEvent(event);
  assert.deepEqual([seen, event.defaultPrevented], [[["a", 40]], true]);
});
