import test from "node:test";
import assert from "node:assert/strict";
import { setupDom, teardownDom } from "../../composer/tests/_dom.js";
import { openHelper } from "./window.js";
// Its own file: a modal keeps the document it first opened in.

test("what the Helper changed or was refused is still said after a reload", () => {
  setupDom();
  try {
    const turn = { you: "do it", reply: "Done as asked", t0: 1, t1: 2, done: ["Changed the postfix", "Refused: delete scene 2"] };
    globalThis.localStorage = { getItem: (k) => (k === "funui_helper_log:kept2" ? JSON.stringify([turn]) : null), setItem() {}, removeItem() {} };
    const project = { id: "kept2", scenes: [] };
    openHelper({ project: { project, pref: () => undefined }, pipeline: { slots: () => [{ node: "FunUIEnhancePrompt", inputs: { engine_model: "a/b::q.gguf" } }] }, api: {} }, null);
    const said = document.body.textContent;
    assert.match(said, /Changed the postfix/);
    assert.match(said, /Refused: delete scene 2/);
  } finally { delete globalThis.localStorage; teardownDom(); }
});
