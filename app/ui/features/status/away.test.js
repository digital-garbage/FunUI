import test from "node:test";
import assert from "node:assert/strict";
import { setupDom, teardownDom } from "../../composer/tests/_dom.js";

test("an app that does not answer is not called a missing backend, and one unanswered look is no news", async (t) => {
  setupDom();
  t.mock.timers.enable({ apis: ["setInterval"] });
  const settle = () => new Promise((r) => setTimeout(r, 5));
  try {
    const { default: status } = await import("./index.js");
    const host = document.createElement("div"); document.body.append(host);
    let up = true;
    const app = { project: { unsaved: true }, on: () => () => {}, say() {}, api: { backend: async () => { if (!up) throw new Error("away"); return { phase: "connected", how: "started", where: "x" }; }, stats: async () => null } };
    const stop = status.setup({ host, app });
    await settle();
    up = false;
    t.mock.timers.tick(5000); await settle();
    assert.doesNotMatch(document.body.textContent, /does not answer/);
    t.mock.timers.tick(5000); await settle();
    assert.match(document.body.textContent, /FunUI does not answer.*Keep this page open/);
    assert.doesNotMatch(document.body.textContent, /backend is gone/);
    host.querySelector("button").click(); await settle();
    assert.doesNotMatch(document.querySelector(".cx-popover").textContent, /Projects and media still work/);
    stop();
  } finally { teardownDom(); }
});
