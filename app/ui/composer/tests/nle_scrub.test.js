import test from "node:test";
import assert from "node:assert/strict";
import { setupDom, teardownDom } from "./_dom.js";
let c;
test.before(async () => { setupDom(); ({ composer: c } = await import("../composer.js")); });
test.after(() => teardownDom());
test("dragging the ruler and head seeks continuously without triggering clip actions", () => {
  const values = [];
  const stage = c.timeline.stage({ pxPerSecond: 100, onSeek: (s) => values.push(s), lanes: [{ id: "v", label: "Video", kind: "video", clips: [{ id: "a", start: 0, dur: 5 }] }] });
  document.body.append(stage.node);
  const content = stage.node.querySelector(".cx-nle-content"), ruler = stage.node.querySelector(".cx-nle-ruler"), grip = stage.node.querySelector(".cx-nle-playhead-grip");
  content.getBoundingClientRect = () => ({ left: 100 });
  const pointer = (node, type, x) => node.dispatchEvent(new window.PointerEvent(type, { clientX: x, pointerId: 1, button: 0, bubbles: true, cancelable: true }));
  pointer(ruler, "pointerdown", 200); pointer(ruler, "pointermove", 350); pointer(ruler, "pointerup", 350);
  pointer(grip, "pointerdown", 350); pointer(grip, "pointermove", 500); pointer(grip, "pointerup", 500);
  assert.deepEqual(values, [1, 2.5, 2.5, 4]);
  assert.equal(stage.node.classList.contains("cx-nle-scrubbing"), false);
  stage.destroy();
});
test("zoomed in, every mark of the ruler has its own label", () => {
  const stage = c.timeline.stage({ pxPerSecond: 200, lanes: [{ id: "v", label: "Video", kind: "video", clips: [{ id: "a", start: 0, dur: 5 }] }] });
  const marks = [...stage.node.querySelectorAll(".cx-nle-tick")].map((t) => t.textContent);
  assert.deepEqual(marks.slice(0, 4), ["00:00", "00:00.5", "00:01", "00:01.5"]);
  assert.equal(new Set(marks).size, marks.length);
  stage.destroy();
});
