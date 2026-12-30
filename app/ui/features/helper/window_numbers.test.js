import test from "node:test";
import assert from "node:assert/strict";
import { setupDom, teardownDom } from "../../composer/tests/_dom.js";
import { openHelper } from "./window.js";
// Its own file: a modal keeps the document it first opened in.

test("after a scene was added the model is told the new numbers, and its next change lands on the scene it means", async () => {
  setupDom();
  try {
    const project = { id: "p", frame_rate: 24, num_frames_per_scene: 97, scenes: [{ id: "a", text: "a dog runs" }, { id: "b", text: `it stops${" and".repeat(10)} 🐶 and more` }] }, told = [];
    let hear = null, end = null;
    const app = { project: { project, pref: () => undefined, edit: (fn) => fn(project) }, pipeline: { slots: () => [{ node: "FunUIEnhancePrompt", inputs: { engine_model: "a/b::q.gguf" } }] },
      api: { enhancerEditDecision: async (id, allow, failed, more) => { told.push([id, allow, failed, more]); return { ok: true }; }, enhancerChatStream: (_body, onEvent) => new Promise((resolve) => { hear = onEvent; end = resolve; }) } };
    openHelper(app, null);
    const modal = document.querySelector(".cx-modal"), box = modal.querySelector("textarea");
    const wait = async (ok) => { for (let i = 0; i < 200 && !ok(); i++) await new Promise((r) => setTimeout(r, 10)); assert.ok(ok()); };
    const allow = async () => { await wait(() => [...document.querySelectorAll("button")].some((b) => b.textContent === "Allow")); const text = document.body.textContent; [...document.querySelectorAll("button")].find((b) => b.textContent === "Allow").click(); return text; };
    box.value = "add a cat"; box.dispatchEvent(new window.Event("input", { bubbles: true }));
    [...modal.querySelectorAll("button")].find((b) => b.textContent === "Ask helper").click();
    await wait(() => hear);
    hear({ kind: "action_request", id: "1", tool: "add_scene", args: { text: "a cat", after: 1 }, summary: "Add a scene after scene 1: a cat" });
    await allow();
    await wait(() => told.length === 1);
    assert.deepEqual(told[0][3], { text: "The scenes are numbered like this now: 1 = a dog runs; 2 = a cat; 3 = it stops and and and and and and and and and and 🐶….", scenes: 3, timeline: [] });
    hear({ kind: "action_request", id: "2", tool: "edit_scene", args: { scene: 3, text: "it sits" }, summary: "Scene 3: change the prompt to: it sits" });
    assert.match(await allow(), /The prompt of scene 3 now: it stops/);
    await wait(() => told.length === 2);
    assert.equal(told[1][3], undefined);
    assert.equal(project.scenes[2].text, "it sits");
    end({ ok: true, reply: "ok" });
    await new Promise((r) => setTimeout(r, 30));
  } finally { teardownDom(); }
});
