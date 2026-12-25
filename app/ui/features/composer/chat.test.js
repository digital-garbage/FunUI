import test from "node:test";
import assert from "node:assert/strict";
import { setupDom, teardownDom } from "../../composer/tests/_dom.js";
import { createDom } from "../../shell/dom.js";
import { addComment, applyNotes, chat, chatHook, learnClock, lengthText, unitLength, aspectText, aspectOf } from "./chat.js";

const slots = [{ id: "e", node: "FunUIEnhancePrompt" }, { id: "x", node: "Other" }];
const project = { editor_settings: { enhance_chat: [{ comment: "warmer", original: "a cat" }, { comment: "old", original: "a dog" }, { comment: "any" }] } };

test("comments reach the enhancer only with the conversation on; off, nothing that was said before goes along", () => {
  const on = [{ ...slots[0], inputs: { to_chat: true } }], r = chatHook({ project, scene: { text: " a cat " }, slots: on });
  assert.deepEqual(JSON.parse(r.inputs.e.chat).map((x) => x.comment), ["warmer", "old", "any"]);
  for (const inputs of [undefined, { to_chat: false }]) assert.deepEqual(chatHook({ project, scene: { text: "a cat" }, slots: [{ ...slots[0], inputs }] }), { inputs: {}, notes: [] });
});

test("no enhancer in the pipeline, or no comments: nothing is sent", () => {
  assert.equal(chatHook({ project, scene: { text: "a cat" }, slots: [slots[1]] }), null);
  assert.equal(chatHook({ project: {}, scene: { text: "a cat" }, slots }), null);
});

test("the Chat tab shows the conversation as bubbles: your prompts on the right, the model's answers on the left, comments under their rewrite", async () => {
  setupDom();
  try {
    const prefs = { enhance_chat: [{ comment: "warmer", run: "r1" }], enhance_chat_epoch: 1 };
    const runs = [{ prompt_id: "r1", conversation: "p:1", ok: true, before: "PRE a fox POST", after: "PRE A red fox runs. POST", asked: "a fox", answered: "A red fox runs.", thinking: "The fox should be red." }, { prompt_id: "r2", conversation: "p:1", ok: true, context: { used: 2048, window: 8192, compact: true }, compacted: true, summary: "A fox story in the snow.", before: "an owl", after: "An owl glides." }, { prompt_id: "r0", conversation: "p:0", ok: true, before: "old", after: "older" }];
    const app = { project: { project: { id: "p", scenes: [] }, pref: (k, d) => prefs[k] ?? d, setPref: (k, v) => { prefs[k] = v; } }, lastRun: { n: 0 }, selection: {}, dom: createDom(),
      pipeline: { slots: () => [{ node: "FunUIEnhancePrompt" }], subscribe: () => () => {} }, api: { enhancerRuns: async () => ({ runs }) }, on: () => () => {} };
    const page = chat(app, () => {});
    document.body.append(page.node);
    await new Promise((r) => setTimeout(r, 0));
    const said = [...page.node.querySelectorAll(".cx-bubble")].map((b) => `${b.classList.contains("cx-bubble-you") ? "you" : "model"}:${b.querySelector(".cx-bubble-body").textContent}`);
    assert.match(page.node.textContent, /Context \(last rewrite\): about 2,048 of 8,192 tokens \(25%\)\. Summarised at 80%\./);
    assert.match(page.node.textContent, /summarised here[\s\S]*Summary the model now works from[\s\S]*A fox story in the snow\./);
    assert.deepEqual(said, ["you:a fox", "model:The fox should be red.", "model:A red fox runs.", "you:warmer", "you:an owl", "model:An owl glides."]);       // the older conversation (p:0) is not shown
  } finally { teardownDom(); }
});

test("comments sit in the order of their chat ids among the messages, even when their run is gone", async () => {
  setupDom();
  try {
    const prefs = { enhance_chat: [{ comment: "late", chat_id: 400 }, { comment: "first", chat_id: 50 }, { comment: "middle", chat_id: 250, run: "gone" }], enhance_chat_epoch: 1 };
    const runs = [{ prompt_id: "r2", conversation: "p:1", ok: true, chat_id: 300, asked: "an owl", answered: "An owl glides.", before: "an owl", after: "An owl glides." }, { prompt_id: "r1", conversation: "p:1", ok: true, chat_id: 100, asked: "a fox", answered: "A red fox runs.", before: "a fox", after: "A red fox runs." }];
    const app = { project: { project: { id: "p", scenes: [] }, pref: (k, d) => prefs[k] ?? d, setPref: (k, v) => { prefs[k] = v; } }, lastRun: { n: 0 }, selection: {}, dom: createDom(),
      pipeline: { slots: () => [{ node: "FunUIEnhancePrompt" }], subscribe: () => () => {} }, api: { enhancerRuns: async () => ({ runs }) }, on: () => () => {} };
    const page = chat(app, () => {});
    document.body.append(page.node);
    await new Promise((r) => setTimeout(r, 0));
    const said = [...page.node.querySelectorAll(".cx-bubble")].map((b) => b.querySelector(".cx-bubble-body").textContent);
    assert.deepEqual(said, ["first", "a fox", "A red fox runs.", "middle", "an owl", "An owl glides.", "late"]);
  } finally { teardownDom(); }
});

test("the Comment button's comment is saved like one from the Chat tab, tied to the last rewrite", () => {
  const prefs = {};
  const app = { project: { project: { scenes: [{ id: "s", text: "a fox" }] }, pref: (k, d) => prefs[k] ?? d, setPref: (k, v) => { prefs[k] = v; } }, lastRun: { typed: "a fox" }, selection: { focus: "s" } };
  assert.equal(addComment(app, "   ", null), false);
  assert.equal(addComment(app, " warmer ", { ok: true, prompt_id: "r1", answered: "A fox runs.", after: "PRE A fox runs." }), true);
  assert.equal(typeof prefs.enhance_chat[0].id, "string");          // each comment has its own id, so a conversation sends it once
  assert.ok(prefs.enhance_chat[0].chat_id > 0);          // and a chat id that only rises
  delete prefs.enhance_chat[0].id; delete prefs.enhance_chat[0].chat_id;
  assert.deepEqual(prefs.enhance_chat, [{ rewrites: { whole: "A fox runs." }, comment: "warmer", run: "r1", original: "a fox" }]);
});

test("a comment takes the next chat id after everything it has seen, on the enhancer's clock, so it keeps its place", () => {
  const base = Date.now() + 10_000_000, prefs = { enhance_chat: [{ comment: "old", chat_id: base - 1000 }] };
  const app = { project: { project: { scenes: [] }, pref: (k, d) => prefs[k] ?? d, setPref: (k, v) => { prefs[k] = v; } }, lastRun: {}, selection: {} };
  learnClock({ now: Date.now() });                       // the enhancer's clock is far behind the numbers it has already given out: ids still go up
  addComment(app, "new", { ok: true, prompt_id: "r9", chat_id: base, after: "x" });
  assert.equal(prefs.enhance_chat[1].chat_id, base + 1);
  learnClock({ now: Date.now() + 50_000 });              // a clock ahead: the comment follows that clock
  addComment(app, "newer", null);
  assert.ok(prefs.enhance_chat[2].chat_id > base + 1);
});

test("in a conversation every comment goes to the enhancer, whatever prompt it was made on", () => {
  const withChat = [{ ...slots[0], inputs: { to_chat: true } }, slots[1]];
  const r = chatHook({ project, scene: { text: "a cat" }, slots: withChat });
  assert.deepEqual(JSON.parse(r.inputs.e.chat).map((x) => x.comment), ["warmer", "old", "any"]);
  assert.equal(r.notes.length, 0);
});

test("Send asks the model now (a conversation and a model of its own are needed); Comment only keeps the note for the next prompt", async () => {
  setupDom();
  try {
    const prefs = {}, asked = [];
    const mk = (inputs) => ({ project: { project: { id: "p", scenes: [] }, pref: (k, d) => prefs[k] ?? d, setPref: (k, v) => { prefs[k] = v; } }, lastRun: { n: 0 }, selection: {}, dom: createDom(),
      pipeline: { slots: () => [{ node: "FunUIEnhancePrompt", inputs }], subscribe: () => () => {} }, api: { enhancerRuns: async () => ({ runs: [] }), enhancerChat: async (b) => { asked.push(b); return { ok: true }; }, enhancerChatStream: async (b) => { asked.push(b); return { ok: true }; } }, on: () => () => {} });
    const open = async (inputs) => { const page = chat(mk(inputs), () => {}); document.body.append(page.node); await new Promise((r) => setTimeout(r, 0)); return page; };
    const button = (page, label) => [...page.node.querySelectorAll("button")].find((b) => b.textContent === label);
    const off = await open({ to_chat: true });                                       // no encoder of its own: nothing to answer with
    assert.equal(button(off, "Send").disabled, true);
    const page = await open({ to_chat: true, encoder_file: "g.safetensors", temperature: 0.5 });
    const box = [...page.node.querySelectorAll("textarea")].pop();        // the Message box comes after the Notes box
    box.value = "make it warmer?"; box.dispatchEvent(new window.Event("input", { bubbles: true }));
    button(page, "Send").click();
    await new Promise((r) => setTimeout(r, 0));
    assert.deepEqual(asked.map((a) => [a.conversation, a.message, a.engine_model, a.temperature]), [["p:0", "make it warmer?", "comfy:g.safetensors", 0.5]]);
    assert.equal(prefs.enhance_chat, undefined);                                    // a message is not a comment
    const before = asked.length;
    button(page, "Refresh").click();                                                // reloads the runs; asks the model nothing
    await new Promise((r) => setTimeout(r, 0));
    assert.equal(asked.length, before);
    box.value = "slower"; box.dispatchEvent(new window.Event("input", { bubbles: true }));
    button(page, "Comment").click();
    assert.equal(prefs.enhance_chat.length, 1);
    assert.equal(asked.length, 1);                                                  // and a comment asks nothing
  } finally { teardownDom(); }
});

test("notes: the model's REMEMBER and FORGET lines edit the list, the notes go to every run, and an empty list sends nothing", () => {
  assert.equal(applyNotes("no rain\nwide shots", ["warm light", "Wide shots"], ["1"]), "wide shots\nwarm light");   // 1 dropped, a repeat not added twice
  assert.equal(applyNotes("a\nb", [], ["B", "#1"]), "");                                                         // by text, or by number with a hash
  const r = chatHook({ project: { editor_settings: { enhance_notes: " warm light " } }, scene: { text: "x" }, slots: [{ id: "e", node: "FunUIEnhancePrompt" }] });
  assert.deepEqual(r.inputs, { e: { notes: "warm light" } });
  assert.equal(chatHook({ project: { editor_settings: { enhance_notes: "  " } }, scene: { text: "x" }, slots: [{ id: "e", node: "FunUIEnhancePrompt" }] }), null);
});

test("the Chat tab opens at the bottom of its scrolling window, and Top ^ goes back to the start", async () => {
  setupDom();
  try {
    const frame = document.createElement("div");
    let top = 40;
    document.body.append(frame);
    const prefs = {};
    const app = { project: { project: { id: "p", scenes: [] }, pref: (k, d) => prefs[k] ?? d, setPref: (k, v) => { prefs[k] = v; } }, lastRun: { n: 0 }, selection: {}, dom: createDom(),
      pipeline: { slots: () => [{ node: "FunUIEnhancePrompt", inputs: {} }], subscribe: () => () => {} }, api: { enhancerRuns: async () => ({ runs: [] }) }, on: () => () => {} };
    const page = chat(app, () => {}), talk = page.node.querySelector(".cx-stack-scroll") || document.createElement("div");
    Object.defineProperty(talk, "scrollHeight", { value: 900 });
    Object.defineProperty(talk, "scrollTop", { get: () => top, set: (v) => { top = v; } });
    frame.append(page.node);
    for (let i = 0; i < 100 && top !== 900; i += 1) await new Promise((r) => setTimeout(r, 20));
    assert.equal(top, 900);                                                         // opened at the end
    [...page.node.querySelectorAll("button")].find((b) => b.textContent === "Top ^").click();
    assert.equal(top, 0);
    assert.ok(!talk.contains(page.node.querySelector("textarea")), "the message box stays below the conversation that scrolls");
  } finally { teardownDom(); }
});

test("the rules the model may edit are the person's own text, else the built-in one", async () => {
  const { rulesOf } = await import("./chat.js");
  const app = { api: { enhancerDefaults: async () => ({ instructions: "Rewrite.", styles: { dynamic: "Dynamic rewrite." }, reference_intro: "Refs:", prompts: { chat_prompt: "Chat.", notes_prompt: "Notes." } }) } };
  const rules = await rulesOf(app, { style: "dynamic", chat_prompt: "My chat rule." });
  assert.equal(rules.instructions, "Dynamic rewrite.");
  assert.equal(rules.chat_prompt, "My chat rule.");
  assert.equal(rules.notes_prompt, "Notes.");
  assert.equal(rules.reference_intro, "Refs:");
  assert.ok(rules.rating_prefix);
});

test("a proposed change to a system prompt opens a diff and waits for Allow or Disallow", async () => {
  setupDom();
  try {
    const { askEdit } = await import("../../shell/editrequest.js");
    for (const [label, want] of [["Allow", true], ["Disallow", false]]) {
      const answer = askEdit({ field: "chat_prompt", old: "Be kind. Answer in one line.", new: "Be kind. Answer in two lines.", reason: "the user wants longer answers" });
      const modal = document.querySelector(".cx-modal");
      assert.match(modal.textContent, /Allow changes to system prompt\?/);
      assert.match(modal.textContent, /Chat answers/);
      assert.match(modal.textContent, /- Answer in one line\./);
      assert.match(modal.textContent, /\+ Answer in two lines\./);
      assert.equal(modal.querySelectorAll(".cx-code-add").length, 1);
      assert.equal(modal.querySelectorAll(".cx-code-del").length, 1);
      [...modal.querySelectorAll("button")].find((b) => b.textContent === label).click();
      assert.equal(await answer, want);
      assert.equal(document.querySelector(".cx-modal"), null);
    }
  } finally { teardownDom(); }
});

test("a model picked from ComfyUI's list, or an older project's saved encoder, runs on the engine", async () => {
  const { engineOf } = await import("./chat.js");
  assert.equal(engineOf({ engine_model: " a/b ", encoder_file: "x.safetensors", self_edit: true }), "a/b");
  assert.equal(engineOf({ encoder_file: "x.safetensors", self_edit: true }), "comfy:x.safetensors");
  assert.equal(engineOf({ encoder_file: "x.safetensors" }), "comfy:x.safetensors");
  assert.equal(engineOf({}), "");
  assert.equal(engineOf({ engine_model: "a/b", encoder_file: "x.safetensors" }), "a/b");      // a v5 project's old switch means nothing here
});


test("the clip's length goes to the enhancer for the VIDEO_LENGTH macro, from the unit's frames and rate", () => {
  assert.equal(lengthText(121, 24), "5.04 seconds (121 frames at 24 fps)");
  assert.equal(lengthText(300, 25), "12.0 seconds (300 frames at 25 fps)");
  assert.equal(lengthText(0, 24), "");
  assert.equal(lengthText(97, 0), "");
  const r = chatHook({ project: { frame_rate: 25 }, scene: {}, slots, frames: 125 });
  assert.deepEqual(r.inputs, { e: { video_length: "5.00 seconds (125 frames at 25 fps)" } });          // no comments or notes needed
  assert.equal(chatHook({ project: {}, scene: {}, slots: [slots[1]], frames: 125 }), null);
  const open = { frame_rate: 25, num_frames_per_scene: 100, scenes: [{ id: "a" }, { id: "b" }] };
  assert.match(unitLength(open, open.scenes[0]), /seconds \(\d+ frames at 25 fps\)/);
});


test("the target aspect ratio comes from the scene's aspect ratio source picture, else the project size, and goes to the enhancer", async () => {
  assert.equal(aspectText(1920, 1080), "16:9 landscape (1920 x 1080)");
  assert.equal(aspectText(720, 1280), "9:16 portrait (720 x 1280)");
  assert.equal(aspectText(512, 512), "1:1 square (512 x 512)");
  assert.equal(aspectText(1000, 440), "2.27:1 landscape (1000 x 440)");
  assert.equal(aspectText(0, 10), "");
  const { sizes } = await import("../../shell/bin.js");
  sizes.set("pic", [1080, 1920]);
  const project = { width: 640, height: 640 };
  assert.equal(aspectOf(project, { source_image: "pic" }), "9:16 portrait (1080 x 1920)");
  assert.equal(aspectOf(project, { source_image: "unknown" }), "1:1 square (640 x 640)");
  assert.equal(aspectOf({}, {}), "");
  const r = chatHook({ project, scene: { source_image: "pic" }, slots });
  assert.deepEqual(r.inputs, { e: { aspect_ratio: "9:16 portrait (1080 x 1920)" } });
  sizes.clear();
});

test("an answer that ends while the next message is being typed still lands in the view", async () => {
  const { setupDom: up, teardownDom: down } = await import("../../composer/tests/_dom.js");
  up();
  try {
    const { chat } = await import("./chat.js");
    const project = { id: "p", scenes: [{ id: "a", text: "x" }] };
    let runs = [], release;
    const gate = new Promise((r) => { release = r; });
    const app = { project: { project, pref: (k, d) => d, setPref() {} }, pipeline: { slots: () => [{ id: "e", node: "FunUIEnhancePrompt", inputs: { to_chat: true, engine_model: "a/b::q.gguf" } }], subscribe: () => () => {} },
      on: () => () => {}, lastRun: { n: 0 }, selection: { focus: "a" }, dom: { typingIn: (node, only) => { const a = document.activeElement; return !!a && node.contains(a) && (!only || a.tagName === only); }, onPage: () => () => {}, onWindow: () => () => {} },
      api: { enhancerRuns: async () => ({ runs }), enhancerLive: async () => ({}), enhancerDefaults: async () => ({}),
        enhancerChatStream: async (body, on) => { on({ kind: "thinking", text: "hm" }); on({ kind: "answer", text: "Understood. I will" }); await gate; runs = [{ prompt_id: "r1", kind: "chat", conversation: "p:0", ok: true, asked: "go", answered: "Understood. I will do the whole thing.", chat_id: 1 }]; return { ok: true, reply: "Understood. I will do the whole thing." }; } } };
    const page = chat(app, () => {});
    document.body.append(page.node);
    await new Promise((r) => setTimeout(r, 30));
    const last = () => [...page.node.querySelectorAll("textarea")].pop();        // the Message box comes after the Notes box
    last().value = "go"; last().dispatchEvent(new window.Event("input", { bubbles: true }));
    [...page.node.querySelectorAll("button")].find((b) => b.textContent === "Send").click();
    for (let i = 0; i < 50 && !page.node.textContent.includes("Understood. I will"); i++) await new Promise((r) => setTimeout(r, 20));
    last().focus(); last().value = "and then"; last().dispatchEvent(new window.Event("input", { bubbles: true }));       // typing the next message while the answer is still forming
    release();
    for (let i = 0; i < 100 && !page.node.textContent.includes("the whole thing"); i++) await new Promise((r) => setTimeout(r, 20));
    assert.match(page.node.textContent, /Understood\. I will do the whole thing\./);
    assert.equal(last().value, "and then");
    assert.equal(document.activeElement, last());                                       // and the caret is back in the message being typed
  } finally { down(); }
});

test("a message that failed comes back above the one being written meanwhile", async () => {
  setupDom();
  const off = [];
  try {
    let fail;
    const gate = new Promise((_, no) => { fail = no; });
    const app = { project: { project: { id: "p", scenes: [] }, pref: (k, d) => d, setPref: () => {} }, lastRun: { n: 0 }, selection: {}, dom: createDom(),
      pipeline: { slots: () => [{ node: "FunUIEnhancePrompt", inputs: { to_chat: true, engine_model: "a/b" } }], subscribe: () => () => {} },
      api: { enhancerRuns: async () => ({ runs: [] }), enhancerLive: async () => ({}), enhancerChatStream: async () => gate }, on: () => () => {} };
    const page = chat(app, (f) => off.push(f));
    document.body.append(page.node);
    await new Promise((r) => setTimeout(r, 0));
    const box = () => page.node.querySelector("textarea[aria-label=Message]");
    const type = (v) => { box().value = v; box().dispatchEvent(new window.Event("input")); };
    type("first message");
    [...page.node.querySelectorAll("button")].find((b) => b.textContent.includes("Send")).click();
    await new Promise((r) => setTimeout(r, 30));
    type("second, still being written");
    fail(new Error("connection lost"));
    await new Promise((r) => setTimeout(r, 50));
    assert.equal(box().value, "first message\n\nsecond, still being written");
    const again = chat(app, (f) => off.push(f)), written = () => again.node.querySelector("textarea[aria-label=Message]").value;          // the tab was left and opened again
    assert.equal(written(), "first message\n\nsecond, still being written");
    app.project.project = { id: "q", scenes: [] };
    assert.equal(chat(app, (f) => off.push(f)).node.querySelector("textarea[aria-label=Message]").value, "", "another project has its own");
  } finally { off.forEach((f) => f()); teardownDom(); }
});

test("a tab opened again shows the message still being answered, and gets it back when that fails", async () => {
  setupDom();
  const off = [];
  try {
    let fail;
    const gate = new Promise((_, no) => { fail = no; });
    const app = { project: { project: { id: "left", scenes: [] }, pref: (k, d) => d, setPref: () => {} }, lastRun: { n: 0 }, selection: {}, dom: createDom(),
      pipeline: { slots: () => [{ node: "FunUIEnhancePrompt", inputs: { to_chat: true, engine_model: "a/b" } }], subscribe: () => () => {} },
      api: { enhancerRuns: async () => { throw new Error("connection lost"); }, enhancerLive: async () => ({}), enhancerChatStream: async () => gate }, on: () => () => {} };
    const first = [], page = chat(app, (f) => first.push(f));
    const box = (at) => at.node.querySelector("textarea[aria-label=Message]"), send = (at) => [...at.node.querySelectorAll("button")].find((b) => b.textContent.includes("Send"));
    box(page).value = "a long message"; box(page).dispatchEvent(new window.Event("input"));
    send(page).click();
    await new Promise((r) => setTimeout(r, 10));
    first.forEach((f) => f());
    const again = chat(app, (f) => off.push(f));
    assert.deepEqual([send(again).disabled, box(again).value, /a long message/.test(again.node.textContent)], [true, "", true]);
    fail(new Error("out of memory"));
    await new Promise((r) => setTimeout(r, 30));
    assert.deepEqual([send(again).disabled, box(again).value], [false, "a long message"]);
  } finally { off.forEach((f) => f()); teardownDom(); }
});

test("one comment can be removed, and only that one", async () => {
  setupDom();
  const off = [];
  try {
    const kept = { enhance_chat: [{ id: "1", chat_id: 1, comment: "warmer" }, { id: "2", chat_id: 2, comment: "no rain" }] };
    const app = { project: { project: { id: "p", scenes: [] }, pref: (k, d) => kept[k] ?? d, setPref: (k, v) => { kept[k] = v; } }, lastRun: { n: 0 }, selection: {}, dom: createDom(),
      pipeline: { slots: () => [{ node: "FunUIEnhancePrompt", inputs: { to_chat: true } }], subscribe: () => () => {} }, api: { enhancerRuns: async () => ({ runs: [] }), enhancerLive: async () => ({}) }, on: () => () => {} };
    const page = chat(app, (f) => off.push(f));
    document.body.append(page.node);
    await new Promise((r) => setTimeout(r, 0));
    const removes = () => [...page.node.querySelectorAll("button[aria-label^='Remove this comment']")];
    assert.equal(removes().length, 2);
    removes()[0].click();
    assert.deepEqual(kept.enhance_chat.map((x) => x.comment), ["no rain"]);
    assert.equal(removes().length, 1);
    assert.doesNotMatch(page.node.textContent, /warmer/);
  } finally { off.forEach((f) => f()); teardownDom(); }
});
