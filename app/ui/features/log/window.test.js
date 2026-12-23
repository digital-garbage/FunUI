import test from "node:test";
import assert from "node:assert/strict";
import { setupDom, teardownDom } from "../../composer/tests/_dom.js";

let mount;
test.before(async () => {
  setupDom();
  ({ mount } = await import("./window.js"));
});
test.after(() => teardownDom());

const dom = { selectingIn: () => false };
const later = () => new Promise((r) => setTimeout(r, 20));

function serve(payload) {
  globalThis.fetch = async () => ({ json: async () => payload });
}

test("only the lines that need a look are coloured; a healthy log is all plain", async () => {
  serve({
    lines: ["got prompt", "[Log] Warning: X | slow", "ValueError: nope", "Prompt executed"],
    tones: ["plain", "warn", "error", "plain"], path: "p",
  });
  const view = mount({ dom, poll: 1e9 });
  await later();
  const spans = [...view.node.querySelectorAll(".cx-code-line")];
  assert.deepEqual(spans.map((s) => s.className.replace("cx-code-line", "").trim()),
    ["", "cx-code-warn", "cx-code-error", ""]);
  view.destroy();

  serve({ lines: ["got prompt", "done"], tones: ["plain", "plain"], path: "p" });
  const calm = mount({ dom, poll: 1e9 });
  await later();
  assert.equal(calm.node.querySelectorAll(".cx-code-warn, .cx-code-error").length, 0);
  calm.destroy();
});

test("an unknown tone paints nothing, and log text stays text", async () => {
  serve({ lines: ["<b>hi</b>"], tones: ["loud"], path: "p" });
  const view = mount({ dom, poll: 1e9 });
  await later();
  assert.equal(view.node.querySelector(".cx-code-line").className, "cx-code-line");
  assert.equal(view.node.querySelector("b"), null);
  view.destroy();
});

test("the log opens as a card under its button, shows the lines and closes with Close", async () => {
  const { open } = await import("./window.js");
  serve({ lines: ["one", "two"], tones: ["plain", "plain"], path: "backend.log" });
  const { composer } = await import("../../composer/composer.js");
  const anchor = composer.button.sm({ label: "Log" });
  document.body.append(anchor.node);
  let closed = 0;
  const pop = open({ dom, anchor, poll: 1e9, onClose: () => { closed += 1; } });
  await later();
  assert.ok(pop.node.classList.contains("cx-popover-wide"));
  assert.equal(pop.node.querySelectorAll(".cx-code-line").length, 2);
  const close = [...pop.node.querySelectorAll("button")].find((b) => b.textContent.trim() === "Close");
  close.click();
  assert.equal(closed, 1);
  assert.equal(document.querySelector(".cx-popover-wide"), null);
});

test("the app's own log can be chosen, and opens by itself when no backend is connected", async () => {
  const asked = [];
  globalThis.fetch = async (url) => { asked.push(url); return { json: async () => (/of=app/.test(url) ? { lines: ["2026-01-01 [Log] Alert: projects | x could not be read"], tones: ["warn"], path: "log.jsonl" } : { lines: [], no_backend: true, detail: "No backend" }) }; };
  let actions = [];
  const view = mount({ dom, poll: 1e9, setFooter: (f) => { actions = f.actions; } });
  await later();
  assert.match(view.node.textContent, /could not be read/);
  assert.equal(view.node.querySelector('[role="radio"][aria-checked="true"]').textContent, "App");
  assert.ok(actions[0].node.disabled, "its log goes on through restarts, there is no previous one");
  [...view.node.querySelectorAll('[role="radio"]')][0].click();
  await later();
  assert.match(view.node.textContent, /No backend/, "chosen by hand it stays on the backend");
  assert.equal(asked.length, 3);
  view.destroy();
});
