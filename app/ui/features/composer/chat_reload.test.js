import test from "node:test";
import assert from "node:assert/strict";
import { setupDom, teardownDom } from "../../composer/tests/_dom.js";
import { createDom } from "../../shell/dom.js";
import { chat, pickUpChat } from "./chat.js";
import { _resetNotices } from "../../composer/elements/notice.js";

test.before(() => setupDom());
test.after(() => { _resetNotices(); teardownDom(); });

const wait = (ms = 20) => new Promise((r) => setTimeout(r, ms));
const rig = (id, api, prefs = {}) => ({ project: { project: { id, scenes: [] }, pref: (k, d) => prefs[k] ?? d, setPref: (k, v) => { prefs[k] = v; } }, lastRun: { n: 0 }, selection: {}, dom: createDom(), on: () => () => {},
  pipeline: { slots: () => [{ id: "e", node: "FunUIEnhancePrompt", inputs: { to_chat: true, engine_model: "a/b" } }], subscribe: () => () => {} }, api: { enhancerRuns: async () => ({ runs: [] }), enhancerLive: async () => ({}), ...api } });
const open = (app, off) => { const page = chat(app, (f) => off.push(f)); document.body.append(page.node); return { page, box: () => page.node.querySelector("textarea[aria-label=Message]"), button: (name) => [...page.node.querySelectorAll("button")].find((b) => b.textContent === name) }; };

test("an answer that was being written when the page was loaded again is followed to its end, and its notes are taken by their text", async () => {
  const off = [], prefs = { enhance_notes: "new one\nwarm light\nno rain" };
  let end, asked = 0;
  const app = rig("again", { enhancerChatAttach: async (ck, on) => {
    asked += 1;
    assert.equal(ck, "again:0");
    on({ kind: "begin", message: "drop the rain note", notes: "warm light\nno rain", seconds: 4 }); on({ kind: "answer", text: "Half an an" });
    return new Promise((r) => { end = r; });
  } }, prefs);
  pickUpChat(app); pickUpChat(app);
  const tab = open(app, off);
  await wait();
  assert.equal(asked, 1);
  assert.match(tab.page.node.textContent, /drop the rain note.*Half an an/s);
  assert.deepEqual([tab.button("Stop").disabled, tab.box().value], [false, ""]);
  end({ ok: true, reply: "Half an answer.", remember: [], forget: ["2"] });
  await wait();
  assert.equal(prefs.enhance_notes, "new one\nwarm light");
  assert.equal(tab.button("Stop").disabled, true);
  off.forEach((f) => f());
});

test("nothing is being written: a reload changes nothing", async () => {
  const off = [], tab = open(rig("quiet", { enhancerChatAttach: async () => null }), off);
  await wait();
  assert.equal(tab.button("Stop").disabled, true);
  assert.equal(tab.page.node.querySelectorAll(".cx-bubble").length, 0);
  off.forEach((f) => f());
});

test("Stop ends the answer and gives the message back", async () => {
  const off = [], stopped = [];
  let end, more;
  const app = rig("stop", { enhancerChatStream: (_b, on) => new Promise((r) => { on({ kind: "answer", text: "A very long" }); more = on; end = r; }), enhancerChatStop: async (ck) => { stopped.push(ck); end({ ok: false, status: "stopped", stopped: true }); } });
  const tab = open(app, off);
  await wait();
  tab.box().value = "tell me everything"; tab.box().dispatchEvent(new window.Event("input", { bubbles: true }));
  tab.button("Send").click(); await wait();
  assert.match(tab.page.node.textContent, /A very long/);
  const stop = tab.button("Stop"), box = tab.box();
  more({ kind: "answer", text: " answer" }); await wait();
  assert.match(tab.page.node.textContent, /A very long answer/);
  assert.ok(stop === tab.button("Stop") && box === tab.box() && stop.isConnected, "a press on Stop is not lost while the words arrive");
  stop.click(); await wait(40);
  assert.deepEqual([stopped, tab.box().value, tab.button("Stop").disabled], [["stop:0"], "tell me everything", true]);
  assert.match(document.body.textContent, /Stopped\. Your message is back/);
  off.forEach((f) => f());
});

test("a dropped connection is followed again instead of losing the answer; a refusal is told at once", async () => {
  const off = [];
  let from = 0;
  const app = rig("drop", { enhancerChatStream: async (_b, on) => { on({ kind: "answer", text: "One tw" }); throw new Error("network"); },
    enhancerChatAttach: async (_ck, on) => { from += 1; if (from === 1) return null; on({ kind: "begin", message: "count" }); on({ kind: "answer", text: "One two three" }); return { ok: true, reply: "One two three", remember: ["counted"] }; } }, {});
  const tab = open(app, off);
  await wait();
  tab.box().value = "count"; tab.box().dispatchEvent(new window.Event("input", { bubbles: true }));
  tab.button("Send").click(); await wait(1150);
  assert.equal(from, 2);
  assert.equal(app.project.pref("enhance_notes"), "counted");
  assert.equal(tab.box().value, "");
  app.api.enhancerChatStream = async () => { throw Object.assign(new Error("no such model"), { status: 422 }); };
  tab.box().value = "again"; tab.box().dispatchEvent(new window.Event("input", { bubbles: true }));
  tab.button("Send").click(); await wait(40);
  assert.deepEqual([from, tab.box().value], [2, "again"]);
  off.forEach((f) => f());
});
