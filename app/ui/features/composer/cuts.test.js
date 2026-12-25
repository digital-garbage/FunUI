import test from "node:test";
import assert from "node:assert/strict";
import { setupDom, teardownDom } from "../../composer/tests/_dom.js";

test.before(() => setupDom());
test.after(() => teardownDom());
const wait = () => new Promise((r) => setTimeout(r, 5));

test("cut words are saved on leaving the box and when the window closes over it, and only when they changed", async () => {
  const { cuts } = await import("./cuts.js");
  const sent = [], ends = [];
  const app = { dom: { typingIn: () => false }, api: { storyMarkers: async () => ({ markers: ["CUT"] }), saveStoryMarkers: async (m) => { sent.push(m); return { markers: m }; } } };
  const page = cuts(app, (f) => ends.push(f));
  document.body.append(page.node);
  await wait();
  const box = () => page.node.querySelector("textarea");
  box().dispatchEvent(new window.Event("change", { bubbles: true }));
  assert.deepEqual(sent, []);
  box().value = "CUT\nNEXT"; box().dispatchEvent(new window.Event("input", { bubbles: true })); box().dispatchEvent(new window.Event("change", { bubbles: true }));
  await wait();
  assert.deepEqual(sent, [["CUT", "NEXT"]]);
  box().value = "THEN"; box().dispatchEvent(new window.Event("input", { bubbles: true }));
  ends.forEach((f) => f());
  await wait();
  assert.deepEqual(sent[1], ["THEN"]);
  page.node.remove();
});
