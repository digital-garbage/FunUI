import test from "node:test";
import assert from "node:assert/strict";
import { setupDom, teardownDom } from "../../composer/tests/_dom.js";

let createSettings, hostFor;
test.before(async () => { setupDom(); ({ createSettings } = await import("../settings.js")); ({ hostFor } = await import("../mounts.js")); });
test.after(() => teardownDom());

// The window must paint the page of the section asked for (it once threw before painting and opened blank).
test("the Settings window shows the page of the section it is opened on, and walks to another by search", async () => {
  const win = createSettings({ menubar: { append() {} } });
  const host = hostFor("settings");
  const make = (word) => (ctx) => { const n = document.createElement("div"); n.textContent = word; return { node: n, destroy() { n.remove(); } }; };
  host.add({ id: "one", title: "One", subtitle: "", icon: "info", tone: "neutral", mount: make("page-one-text"), keywords: "one" });
  host.add({ id: "two", title: "Two", subtitle: "", icon: "info", tone: "neutral", mount: make("page-two-text"), keywords: "two" });
  const errors = [];
  const onError = (e) => errors.push(e.message || String(e));
  window.addEventListener("error", onError);
  win.open("one");
  await new Promise((r) => setTimeout(r, 20));
  assert.match(document.body.textContent, /page-one-text/, "the opened section is drawn");
  win.open("two");
  await new Promise((r) => setTimeout(r, 20));
  assert.match(document.body.textContent, /page-two-text/, "another section replaces it");
  assert.deepEqual(errors, []);
  window.removeEventListener("error", onError);
});
