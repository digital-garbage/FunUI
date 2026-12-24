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
