import test from "node:test";
import assert from "node:assert/strict";
import { createDom } from "../../shell/dom.js";
import { setupDom, teardownDom } from "../../composer/tests/_dom.js";

let hub;
test.before(async () => {
  setupDom();
  Object.assign(globalThis, { HTMLTextAreaElement: window.HTMLTextAreaElement, requestAnimationFrame: window.requestAnimationFrame.bind(window), cancelAnimationFrame: window.cancelAnimationFrame.bind(window) });
  hub = (await import("./index.js")).default;
});
test.after(() => teardownDom());

test("the bulb sits inside its prompt box's bottom-right corner, and follows the box when its window is moved", async () => {
  const app = { dom: createDom(), project: { pref: () => true }, api: {}, selection: {}, editorSettings: [] };
  const off = hub.setup({ host: document.createElement("div"), app });
  try {
    const box = document.createElement("textarea");
    box.setAttribute("aria-label", "Global prompt");
    document.body.append(box);
    let left = 100;
    box.getBoundingClientRect = () => ({ left, right: left + 300, top: 200, bottom: 300, width: 300, height: 100 });
    box.focus();
    await new Promise((r) => setTimeout(r, 50));
    const bulb = [...document.body.querySelectorAll("button")].find((b) => (b.title || "") === "Shortcut ideas");
    bulb.getBoundingClientRect = () => ({ width: 24, height: 20 });
    await new Promise((r) => setTimeout(r, 50));
    assert.deepEqual([bulb.style.left, bulb.style.top], ["360px", "276px"], "inside the box, left of its resize grip, above its bottom edge");
    left = 500;                                      // the Composer window dragged: no page event says so
    await new Promise((r) => setTimeout(r, 80));
    assert.equal(bulb.style.left, "760px");
  } finally { off(); }
});

test("picking an idea puts it into the prompt box, and pressing it never takes the caret away", async () => {
  const app = { dom: createDom(), project: { pref: () => true, scenes: [], project: { scenes: [] } }, selection: {}, editorSettings: [],
    api: { shortcuts: async () => ({ shortcuts: [{ name: "WALKIN", triggers: ["WALKIN"], replacements: ["walks in"], category: "move" }] }), suggestionStats: async () => ({}) } };
  const off = hub.setup({ host: document.createElement("div"), app });
  const box = document.createElement("textarea");
  try {
    box.setAttribute("aria-label", "Prompt");
    box.getBoundingClientRect = () => ({ left: 100, right: 400, top: 200, bottom: 300, width: 300, height: 100 });
    document.body.append(box);
    box.focus();
    await new Promise((r) => setTimeout(r, 50));
    const find = (test) => [...document.body.querySelectorAll("button")].find(test);
    const down = (node) => !node.dispatchEvent(new window.MouseEvent("mousedown", { bubbles: true, cancelable: true }));
    const bulb = find((b) => b.title === "Shortcut ideas");
    assert.ok(down(bulb), "the bulb leaves the caret alone");
    bulb.click();
    await new Promise((r) => setTimeout(r, 30));
    const idea = find((b) => b.textContent.startsWith("WALKIN"));
    assert.ok(down(idea), "so does an idea");
    idea.click();
    assert.match(box.value, /WALKIN/);
  } finally { off(); box.remove(); }
});
