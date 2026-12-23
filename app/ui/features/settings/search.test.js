import test from "node:test";
import assert from "node:assert/strict";
import { setupDom, teardownDom } from "../../composer/tests/_dom.js";

let c, hub, editorRows;
test.before(async () => { setupDom(); ({ composer: c } = await import("../../composer/composer.js")); ({ default: hub, editorRows } = await import("./index.js")); });
test.after(() => teardownDom());

test("the search box of Settings finds the rows people see on its pages", () => {
  const pages = [];
  const app = { api: {}, theme: {}, dom: {}, editorSettings: [() => c.inset.group({ label: "Render", rows: [c.toggle.default({ label: "Keep the clips' own frame rate" }), c.field.default({ label: "Prompt autocomplete", control: c.input.md({ label: "x" }) })] })],
    pipeline: { ensureLoaded: async () => {}, subscribe: () => () => {}, modulesById: () => ({}), currentValues: () => ({}) } };
  hub.setup({ host: { add: (p) => pages.push(p) }, app });
  const list = c.filterList.md({ items: pages.map((p) => ({ id: p.id, label: p.title, keywords: p.keywords })), extra: (q) => (pages.find((p) => p.id === "editor").search(q)) });
  const box = list.node.querySelector("input");
  const found = (q) => { box.value = q; box.dispatchEvent(new window.Event("input", { bubbles: true })); return [...list.node.querySelectorAll(".cx-filter-label")].map((n) => n.textContent); };
  assert.deepEqual(found("frame rate"), ["Keep the clips' own frame rate"]);
  assert.deepEqual(found("prompt autocomplete"), ["Prompt autocomplete"]);
  for (const [q, page] of [["colour scheme", "Appearance"], ["files on the backend", "Backend"], ["disconnect", "Backend"], ["saved ratings", "Refinement & Taste"], ["record block", "Refinement & Taste"], ["roll back", "Updates"]]) assert.ok(found(q).includes(page), q);
  assert.deepEqual(found("zebra"), []);
  assert.deepEqual(editorRows({ editorSettings: [() => { throw new Error("no project"); }] }, "a"), []);
});
