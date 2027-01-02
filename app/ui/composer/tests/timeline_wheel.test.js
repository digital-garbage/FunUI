import test from "node:test";
import assert from "node:assert/strict";
import { setupDom, teardownDom } from "./_dom.js";

test("a mouse wheel over the timeline runs it sideways, unless the lanes scroll down", async () => {
  setupDom();
  try {
    const { composer: c } = await import("../composer.js");
    const view = c.timeline.stage({ lanes: [] }), node = view.node;
    const size = (name, value) => Object.defineProperty(node, name, { configurable: true, value });
    size("clientHeight", 100); size("scrollHeight", 100);
    let at = 0;
    Object.defineProperty(node, "scrollLeft", { configurable: true, get: () => at, set: (v) => { at = Math.max(0, v); } });
    const wheel = (more) => { const e = new window.Event("wheel", { bubbles: true, cancelable: true }); Object.assign(e, { deltaX: 0, deltaY: 120, deltaMode: 0 }, more); node.dispatchEvent(e); return e.defaultPrevented; };
    assert.equal(wheel(), true);
    assert.equal(at, 120);
    assert.equal(wheel({ ctrlKey: true }), false);          // zooming the page stays the browser's
    size("scrollHeight", 200);
    assert.equal(wheel(), false);
    assert.equal(at, 120);
    view.destroy();
  } finally { teardownDom(); }
});
