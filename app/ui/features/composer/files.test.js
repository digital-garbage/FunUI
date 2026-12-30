import test from "node:test";
import assert from "node:assert/strict";
import { setupDom, teardownDom } from "../../composer/tests/_dom.js";

let files;
test.before(async () => { setupDom(); ({ files } = await import("./files.js")); });
test.after(() => teardownDom());

test("Files shows a loading state while it waits for backend data", async () => {
  let finish;
  const waiting = new Promise((resolve) => { finish = resolve; });
  const page = files({ api: { caches: async () => ({ caches: [] }), libraryFiles: () => waiting, tasteKeys: async () => ({ keys: [] }) } });
  assert.match(page.node.textContent, /Loading project files from the backend/);
  finish({ dir: "/x", files: [] });
  await new Promise((r) => setTimeout(r, 0));
  assert.doesNotMatch(page.node.textContent, /Loading project files from the backend/);
});

test("Files lists the library files and the taste keys; with no taste module it shows the library alone", async () => {
  const lib = { dir: "/x", files: [{ name: "shortcuts.json", size: 2048 }] };
  const page = files({ api: { caches: async () => ({ caches: [] }), libraryFiles: async () => lib, tasteKeys: async () => ({ keys: ["portraits"] }) } });
  await new Promise((r) => setTimeout(r, 0));
  assert.match(page.node.textContent, /shortcuts\.json.*2\.0 KB/);
  assert.match(page.node.textContent, /Taste keys.*portraits/);
  const bare = files({ api: { caches: async () => ({ caches: [] }), libraryFiles: async () => lib, tasteKeys: async () => { throw new Error("404"); } } });
  await new Promise((r) => setTimeout(r, 0));
  assert.match(bare.node.textContent, /shortcuts\.json/);
  assert.doesNotMatch(bare.node.textContent, /Taste keys/);
});

test("a taste key splits into its kinds, each with what it is for and its own delete", async () => {
  const lib = { dir: "/x", files: [] };
  const api = { caches: async () => ({ caches: [] }), libraryFiles: async () => lib, tasteKeys: async () => ({ keys: ["portraits"] }),
    tasteKindsOf: async () => ({ kinds: [{ kind: "reins", title: "Taste steering (REINS)", hint: "Per-block steering", bytes: 2048 }] }),
    clearTasteKind: async () => ({ kinds: [] }) };
  const page = files({ api });
  await new Promise((r) => setTimeout(r, 0)); await new Promise((r) => setTimeout(r, 0));
  assert.match(page.node.textContent, /Taste steering \(REINS\).*Per-block steering.*2\.0 KB/);
  assert.ok([...page.node.querySelectorAll("button")].some((b) => /Delete key/.test(b.textContent)));
});

test("a feature is deleted the same way as in its own panel, and says how many ratings it holds", async () => {
  const cleared = [], wait = () => new Promise((r) => setTimeout(r, 10));
  const page = files({ api: { caches: async () => ({ caches: [] }), libraryFiles: async () => ({ dir: "/x", files: [] }), tasteKeys: async () => ({ keys: ["default"] }),
    tasteKindsOf: async () => ({ kinds: [{ kind: "attention_steering", title: "Attention steering", hint: "Focus", bytes: 2048,
      file: "attention_steering.npz", fileBytes: 2048, ratings: 15, observations: 13, forecasts: 1, trajectories: 7 }] }),
    clearTasteKind: async (...a) => cleared.push(a) } });
  document.body.append(page.node);
  await wait();
  assert.match(page.node.textContent, /Taste keys.*default.*Attention steering.*15 ratings.*13 observations.*1 prediction.*7 motion records.*2\.0 KB/);
  [...page.node.querySelectorAll("button")].find((b) => b.textContent.trim() === "Delete").click();
  await wait();
  assert.match(document.body.textContent, /everything Attention steering learned under the Taste key “default”/);
  [...document.querySelectorAll("[role=dialog] button, .cx-modal button")].findLast((b) => b.textContent.trim() === "Delete").click();
  await wait();
  assert.deepEqual(cleared, [["default", "attention_steering"]]);
});

test("every cache has one row and one Delete; a refusal is said, and the open project hears that generated files went", async () => {
  const dropped = [], said = [], wait = () => new Promise((r) => setTimeout(r, 10));
  globalThis.localStorage = Object.defineProperties({}, { getItem: { value(k) { return this[k] ?? null; } }, setItem: { value(k, v) { this[k] = String(v); } }, removeItem: { value(k) { delete this[k]; } } });
  localStorage.setItem("funui_helper_log:p1", JSON.stringify([{ you: "make it longer", t0: 1, t1: 2 }]));
  const page = files({ say: (what) => said.push(what), project: { flush: async () => dropped.push("saved") }, api: { libraryFiles: async () => ({ dir: "/x", files: [] }), tasteKeys: async () => ({ keys: [] }), enhancerChatClear: async (id) => dropped.push(id),
    caches: async () => ({ caches: [{ id: "generated", title: "Generated files", hint: "Clips made.", lost: "Delete everything generated?", files: 3, size: 2048 }] }),
    deleteCache: async (id) => { dropped.push(id); } } });
  document.body.append(page.node);
  await wait();
  assert.match(page.node.textContent, /Caches on this computer.*Generated files.*3 files · 2\.0 KB.*Helper conversations.*1 project/);
  const press = async (n) => {
    [...page.node.querySelectorAll("button")].filter((b) => b.textContent.trim() === "Delete")[n].click();
    await wait();
    [...document.querySelectorAll("[role=dialog] button, .cx-modal button")].findLast((b) => b.textContent.trim() === "Delete").click();
    await wait();
  };
  await press(0);
  assert.deepEqual([dropped, said], [["saved", "generated"], ["files.deleted"]]);
  await press(1);
  assert.equal(localStorage.getItem("funui_helper_log:p1"), null);
  assert.deepEqual(dropped, ["saved", "generated", "helper:p1"]);
  assert.doesNotMatch(page.node.textContent, /Helper conversations/);
});
