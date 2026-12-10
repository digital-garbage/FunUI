import test from "node:test";
import assert from "node:assert/strict";
import { setupDom, teardownDom } from "../../composer/tests/_dom.js";

let peek;
test.before(async () => { setupDom(); globalThis.localStorage = window.localStorage; peek = (await import("./index.js")).default; });
test.after(() => { delete globalThis.localStorage; teardownDom(); });

test("the Timeline menu choice turns the frame's auto-hide on and off, remembers it, and switches it off when removed", () => {
  localStorage.clear();
  const calls = [], app = { peek: { set: (on) => calls.push(on) } };
  const off = peek.setup({ host: document.createElement("div"), app });
  assert.deepEqual(calls, [false]);
  assert.equal(app.timelineAuto.on(), false);
  app.timelineAuto.toggle();
  assert.deepEqual(calls, [false, true]);
  assert.equal(localStorage.getItem("funui_timeline_peek"), "1");
  assert.equal(app.timelineAuto.on(), true);
  app.timelineAuto.toggle();
  assert.equal(localStorage.getItem("funui_timeline_peek"), null);
  off();
  assert.equal(calls.at(-1), false);
  assert.equal(app.timelineAuto, undefined);
});
