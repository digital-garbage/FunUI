import test from "node:test";
import assert from "node:assert/strict";
import { setupDom, teardownDom } from "../../composer/tests/_dom.js";
import { openHelper } from "./window.js";
// Its own file: a modal keeps the document it first opened in.

test("a change the helper made has an Undo beside its line, which takes it back once", async () => {
  setupDom();
  try {
    const project = { id: "undo", frame_rate: 24, num_frames_per_scene: 97, scenes: [{ id: "a", text: "a dog runs" }] }, values = { sla: { strength: 1 } };
    let push = null, finish = null;
    const app = { project: { project, pref: () => undefined, edit: (fn) => fn(project) },
      pipeline: { slots: () => [{ id: "e", node: "FunUIEnhancePrompt", inputs: { engine_model: "a/b::q.gguf" } }], modulesById: () => ({ sla: { settings: { strength: {} } } }), currentValues: () => values, saveNotes: () => [], setModuleValue: async (m, k, v) => { values[m][k] = v; } },
      api: { enhancerEditDecision: async () => ({ ok: true }), enhancerChatStop: async () => {}, enhancerChatStream: (_b, on) => new Promise((resolve) => { push = on; finish = resolve; }) } };
    openHelper(app, null);
    const modal = document.querySelector(".cx-modal"), box = modal.querySelector("textarea");
    const press = (label, root = document) => [...root.querySelectorAll("button")].filter((b) => b.textContent.trim() === label).pop()?.click();
    const wait = async (ok) => { for (let i = 0; i < 200 && !ok(); i++) await new Promise((r) => setTimeout(r, 10)); assert.ok(ok()); };
    box.value = "go"; box.dispatchEvent(new window.Event("input", { bubbles: true }));
    press("Ask helper", modal);
    await wait(() => push);
    const allow = async (id, tool, args) => { push({ kind: "action_request", id, tool, args, summary: tool, left: 600 }); await wait(() => [...document.querySelectorAll("button")].some((b) => b.textContent.trim() === "Allow")); press("Allow"); };
    await allow("1", "set_setting", { module: "sla", setting: "strength", value: 5, title: "SLA" });
    await wait(() => /set to 5/.test(modal.textContent));
    finish({ ok: true, reply: "all done" });
    await wait(() => /all done/.test(modal.textContent));
    assert.equal(values.sla.strength, 5);
    const undos = () => [...modal.querySelectorAll("button")].filter((b) => b.textContent.trim() === "Undo");
    assert.equal(undos().length, 1);
    undos()[0].click();
    await wait(() => /set to 5 \(undone\)/.test(modal.textContent));
    assert.equal(values.sla.strength, 1);
    assert.equal(undos().length, 0);
  } finally { teardownDom(); }
});
