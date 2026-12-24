import test from "node:test";
import assert from "node:assert/strict";
import { elapsed } from "./progress.js";

test("elapsed reads as minutes and seconds", () => {
  assert.equal(elapsed(0), "00m 00s");
  assert.equal(elapsed(72_900), "01m 12s");
  assert.equal(elapsed(-5), "00m 00s");
});

test("a run of several scenes says which one is being made and how many come after it", async () => {
  const { setupDom, teardownDom } = await import("../../composer/tests/_dom.js");
  setupDom();
  try {
    const feature = (await import("./progress.js")).default;
    let turn = { scene: 3, left: 2 }, hear;
    const host = document.createElement("div");
    const g = { state: () => ({ phase: "running", node: "sample", progress: { value: 7, max: 8 } }), subscribe: (fn) => { hear = fn; return () => {}; } };
    const off = feature.setup({ host, app: { generate: g, runner: { turn: () => turn } } });
    assert.match(host.textContent, /^Scene 3, 2 after it · Sampling · Step 7\/8 · 00m 0\ds$/);
    turn = { scene: 5, left: 0 }; hear();
    assert.match(host.textContent, /^Scene 5, the last one · /);
    turn = null; hear();
    assert.match(host.textContent, /^Sampling/);
    off();
  } finally { teardownDom(); }
});
