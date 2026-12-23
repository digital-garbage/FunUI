import test from "node:test";
import assert from "node:assert/strict";
import { setupDom, teardownDom } from "../../composer/tests/_dom.js";

let createReconnect;
test.before(async () => { setupDom(); ({ createReconnect } = await import("./reconnect.js")); });
test.after(() => teardownDom());

const lost = (more = {}) => ({ phase: "reconnecting", lost: { name: "root@box over SSH", of: 10, tries: 3, gave_up: false, why: "", here: true, ...more } });
const card = () => document.querySelector(".cx-modal-card, .cx-modal");
const button = (label) => [...document.querySelectorAll(".cx-modal-foot button")].find((b) => b.textContent.trim() === label);
const tick = () => new Promise((r) => setTimeout(r, 5));

test("the window counts the tries, keeps its buttons in place and closes when the backend is back", () => {
  const win = createReconnect({ api: {}, dom: { blur: () => document.activeElement?.blur() } });
  win.update(lost());
  const text = () => document.querySelector(".cx-modal-layer").textContent;
  assert.match(text(), /root@box over SSH stopped answering/);
  assert.match(text(), /try 3 of 10/);
  assert.equal(document.querySelector('[role="progressbar"]').getAttribute("aria-valuenow"), "3");
  const buttons = () => [...document.querySelectorAll(".cx-modal-foot button")].map((b) => b.textContent.trim());
  assert.deepEqual(buttons(), ["Cancel", "Use this computer", "Try again"]);
  assert.ok(button("Try again").disabled && !button("Cancel").disabled);
  assert.notEqual(document.activeElement?.tagName, "BUTTON");
  win.update({ ...lost({ tries: 10, gave_up: true, why: "refused" }), phase: "none" });
  assert.match(text(), /could not be reached in 10 tries/);
  assert.match(text(), /refused/);
  assert.deepEqual(buttons(), ["Cancel", "Use this computer", "Try again"]);
  assert.ok(!button("Try again").disabled);
  win.update({ phase: "connected", how: "remote", lost: null });
  assert.equal(document.querySelector(".cx-modal-layer"), null);
});

test("with no backend on this computer there is no switch to it", () => {
  const win = createReconnect({ api: {} });
  win.update(lost({ here: false }));
  assert.equal(button("Use this computer"), undefined);
  win.close();
});

test("each button says what to do, and all wait for the answer", async () => {
  const asked = [], answers = [];
  let release;
  const win = createReconnect({ api: { backendLost: (what) => { asked.push(what); return new Promise((r) => { release = r; }); } }, onAnswer: (s) => { answers.push(s); win.update(s); } });
  win.update(lost());
  button("Use this computer").click();
  await tick();
  assert.ok(["Cancel", "Use this computer", "Try again"].every((l) => button(l).disabled));
  assert.match(document.querySelector(".cx-modal-layer").textContent, /Starting the backend on this computer/);
  win.update({ phase: "searching", lost: null });
  assert.ok(document.querySelector(".cx-modal-layer"), "it stays until the answer is there");
  release({ phase: "connected", how: "started", lost: null });
  await tick();
  assert.deepEqual(asked, ["here"]);
  assert.equal(answers.length, 1);
  assert.equal(document.querySelector(".cx-modal-layer"), null);
  win.update(lost());
  button("Cancel").click();
  await tick();
  release({ phase: "none", stopped: true, lost: null });
  await tick();
  assert.deepEqual(asked, ["here", "cancel"]);
  assert.equal(document.querySelector(".cx-modal-layer"), null);
});
