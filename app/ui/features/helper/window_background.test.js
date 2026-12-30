import test from "node:test";
import assert from "node:assert/strict";
import { setupDom, teardownDom } from "../../composer/tests/_dom.js";
import { openHelper } from "./window.js";
// Its own file: a modal keeps the document it first opened in.

test("a change the helper asks for is put to the person even when the Helper window was closed", async () => {
  setupDom();
  try {
    const project = { id: "bg", frame_rate: 24, num_frames_per_scene: 97, scenes: [{ id: "a", text: "a dog runs" }] };
    let hear = null, finish = null, decided = null;
    const app = { project: { project, pref: () => undefined, edit: (fn) => fn(project) }, pipeline: { slots: () => [{ node: "FunUIEnhancePrompt", inputs: { engine_model: "a/b::q.gguf" } }] },
      api: { enhancerEditDecision: async (id, yes) => { decided = { id, yes }; return { ok: true }; }, enhancerChatStop: async () => {},
        enhancerChatStream: (_body, fn) => new Promise((resolve) => { hear = fn; finish = resolve; }) } };
    const wait = async (ok) => { for (let i = 0; i < 100 && !ok(); i++) await new Promise((r) => setTimeout(r, 10)); };
    const win = openHelper(app, null);
    const modal = document.querySelector(".cx-modal");
    const box = modal.querySelector("textarea");
    box.value = "set the clip length"; box.dispatchEvent(new window.Event("input", { bubbles: true }));
    [...modal.querySelectorAll("button")].find((b) => b.textContent === "Ask helper").click();
    await wait(() => hear);
    win.close("manual");
    hear({ kind: "action_request", id: "x1", tool: "set_project", args: { clip_seconds: 4 }, summary: "Set the clip length to 4 s", reason: "asked", left: 600 });
    await wait(() => [...document.querySelectorAll(".cx-modal")].some((m) => /Allow the helper/.test(m.textContent)));
    const ask = [...document.querySelectorAll(".cx-modal")].find((m) => /Allow the helper/.test(m.textContent));
    assert.ok(ask, "the question is shown with the Helper window closed");
    [...ask.querySelectorAll("button")].find((b) => b.textContent === "Allow").click();
    await wait(() => decided);
    assert.equal(decided.yes, true);
    finish({ ok: true, reply: "done" });
    await new Promise((r) => setTimeout(r, 60));
  } finally { teardownDom(); }
});
