import test from "node:test";
import assert from "node:assert/strict";
import { setupDom, teardownDom } from "../../composer/tests/_dom.js";
import { openHelper } from "./window.js";
// Its own file: a modal keeps the document it first opened in.

test("an Allow clicked after another project was opened changes nothing in that other project", async () => {
  setupDom();
  const store = new Map();
  globalThis.localStorage = { getItem: (k) => (store.has(k) ? store.get(k) : null), setItem: (k, v) => store.set(k, String(v)), removeItem: (k) => store.delete(k) };
  try {
    const first = { id: "p", frame_rate: 24, num_frames_per_scene: 97, scenes: [{ id: "a", text: "a dog runs" }] };
    const second = { id: "q", frame_rate: 24, num_frames_per_scene: 97, scenes: [{ id: "b", text: "a cat sleeps" }] };
    const decided = [], holder = { project: first };
    const app = { project: { get project() { return holder.project; }, pref: () => undefined, edit: (fn) => fn(holder.project) }, pipeline: { slots: () => [{ node: "FunUIEnhancePrompt", inputs: { engine_model: "a/b::q.gguf" } }] },
      api: { enhancerEditDecision: async (id, yes, why) => { decided.push([id, yes, why]); },
        enhancerChatStream: async (body, on) => { on({ kind: "thinking", text: "scene 1" }); on({ kind: "action_request", id: "act-1", tool: "edit_scene", args: { scene: 1, text: "a dog sits" }, summary: "Scene 1: change the prompt to: a dog sits", reason: "asked" }); await new Promise((r) => setTimeout(r, 120)); return { ok: true, reply: "Done." }; } } };
    openHelper(app, null);
    const modal = document.querySelector(".cx-modal");
    const box = modal.querySelector("textarea");
    box.value = "make the dog sit"; box.dispatchEvent(new window.Event("input", { bubbles: true }));
    [...modal.querySelectorAll("button")].find((b) => b.textContent === "Ask helper").click();
    for (let i = 0; i < 50 && document.querySelectorAll(".cx-modal").length < 2; i++) await new Promise((r) => setTimeout(r, 10));
    const card = [...document.querySelectorAll(".cx-modal")].pop();
    holder.project = second;                                               // the person opened another project while the question waited
    [...card.querySelectorAll("button")].find((b) => b.textContent === "Allow").click();
    for (let i = 0; i < 50 && !decided.length; i++) await new Promise((r) => setTimeout(r, 10));
    assert.equal(decided[0][1], false);
    assert.match(decided[0][2], /another project/);
    assert.equal(second.scenes[0].text, "a cat sleeps");
    assert.equal(first.scenes[0].text, "a dog runs");
    await new Promise((r) => setTimeout(r, 250));
    const kept = (id) => JSON.parse(localStorage.getItem(`funui_helper_log:${id}`) || "[]").map((t) => [t.you, t.reply]);
    assert.deepEqual(kept("p"), [["make the dog sit", "Done."]], "the answer is kept in the project it was asked in");
    assert.deepEqual(kept("q"), []);
  } finally { delete globalThis.localStorage; teardownDom(); }
});
