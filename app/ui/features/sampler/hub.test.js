import test from "node:test";
import assert from "node:assert/strict";
import { setupDom, teardownDom } from "../../composer/tests/_dom.js";

let hub;
test.before(async () => { setupDom(); hub = (await import("./index.js")).default; });
test.after(() => teardownDom());

test("the Sampler window shows the pipeline's steps and sampler, and a change saves into that slot", async () => {
  const saved = [];
  const slot = { id: "sampler", node: "S", inputs: { steps: 20, sampler_name: "euler", seed: 0 },
    roles: [{ at: "generation.sampling", input: "steps", label: "Steps" }, { at: "generation.sampling", input: "sampler_name", label: "Sampler" }, { at: "generation.seed", input: "seed" }] };
  const ps = { slots: () => [slot], activeModules: () => [], useful: () => true, usefulness: () => () => true, currentValues: () => ({}), loading: () => false, loadError: () => null,
    subscribe: () => () => {}, ensureLoaded: async () => {}, save: async (b) => { saved.push(b); Object.assign(slot.inputs, b.inputs.sampler); } };
  const api = { describeNodes: async () => ({ nodes: { S: { widgets: [{ name: "steps", type: "INT", min: 1, max: 100 }, { name: "sampler_name", type: "COMBO", choices: ["euler", "dpmpp_2m"] }, { name: "seed", type: "INT" }] } } }) };
  const host = document.createElement("div");
  document.body.append(host);
  hub.setup({ host, app: { pipeline: ps, api, on: () => () => {}, actions: null } });
  await new Promise((r) => setTimeout(r, 0));
  const button = host.querySelector("button");
  assert.equal(button.hidden, false, "shown with no sampling module, because the pipeline marks sampling inputs");
  button.click();
  await new Promise((r) => setTimeout(r, 0));
  const text = document.body.textContent;
  assert.match(text, /Steps/);
  assert.match(text, /Sampler/);
  const select = [...document.querySelectorAll("select")].find((s) => [...s.options].some((o) => o.value === "dpmpp_2m"));
  select.value = "dpmpp_2m";
  select.dispatchEvent(new Event("change", { bubbles: true }));
  await new Promise((r) => setTimeout(r, 0));
  assert.deepStrictEqual(saved, [{ inputs: { sampler: { sampler_name: "dpmpp_2m" } } }]);
});

test("when the pipeline's options cannot be read, the window says where to change them", async () => {
  const slot = { id: "sampler", node: "S", inputs: { steps: 20 }, roles: [{ at: "generation.sampling", input: "steps", label: "Steps" }] };
  const ps = { slots: () => [slot], activeModules: () => [], useful: () => true, usefulness: () => () => true, currentValues: () => ({}), loading: () => false, loadError: () => null,
    subscribe: () => () => {}, ensureLoaded: async () => {}, save: async () => {} };
  const host = document.createElement("div");
  document.body.append(host);
  hub.setup({ host, app: { pipeline: ps, api: { describeNodes: async () => { throw new Error("offline"); } }, on: () => () => {}, actions: null } });
  await new Promise((r) => setTimeout(r, 0));
  host.querySelector("button").click();
  await new Promise((r) => setTimeout(r, 0));
  assert.match(document.body.textContent, /could not be read from the pipeline/);
});

test("typing a value back to what the window opened with is saved, though the window was not redrawn in between", async () => {
  let live = [{ id: "sampler", node: "S", inputs: { steps: 7 }, roles: [{ at: "generation.sampling", input: "steps", label: "Steps" }] }];
  const saved = [];
  const ps = { slots: () => live, activeModules: () => [], useful: () => true, usefulness: () => () => true, currentValues: () => ({}), loading: () => false, loadError: () => null,
    subscribe: () => () => {}, ensureLoaded: async () => {},
    save: async (b) => { saved.push(b.inputs.sampler.steps); live = [{ ...live[0], inputs: { ...live[0].inputs, ...b.inputs.sampler } }]; } };
  const host = document.createElement("div");
  document.body.append(host);
  hub.setup({ host, app: { pipeline: ps, api: { describeNodes: async () => ({ nodes: { S: { widgets: [{ name: "steps", type: "INT", min: 1, max: 100 }] } } }) }, on: () => () => {}, actions: null } });
  await new Promise((r) => setTimeout(r, 0));
  host.querySelector("button").click();
  await new Promise((r) => setTimeout(r, 0));
  const input = [...document.querySelectorAll("input[type=number]")].pop();
  for (const v of ["20", "7"]) {
    input.value = v;
    input.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", bubbles: true }));
    await new Promise((r) => setTimeout(r, 0));
  }
  assert.deepStrictEqual(saved, [20, 7]);
});

test("a value that could not be saved is not left on screen: the window shows what will run and says why", async () => {
  const live = [{ id: "sampler", node: "S", inputs: { steps: 7 }, roles: [{ at: "generation.sampling", input: "steps", label: "Steps" }] }];
  const ps = { slots: () => live, activeModules: () => [], useful: () => true, usefulness: () => () => true, currentValues: () => ({}), loading: () => false, loadError: () => null,
    subscribe: () => () => {}, ensureLoaded: async () => {}, save: async () => {}, saveNotes: () => ["Could not save: down"] };
  const host = document.createElement("div");
  document.body.append(host);
  hub.setup({ host, app: { pipeline: ps, api: { describeNodes: async () => ({ nodes: { S: { widgets: [{ name: "steps", type: "INT", min: 1, max: 100 }] } } }) }, on: () => () => {}, actions: null } });
  await new Promise((r) => setTimeout(r, 0));
  host.querySelector("button").click();
  await new Promise((r) => setTimeout(r, 0));
  let input = [...document.querySelectorAll("input[type=number]")].pop();
  input.value = "25";
  input.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", bubbles: true }));
  await new Promise((r) => setTimeout(r, 0));
  input = [...document.querySelectorAll("input[type=number]")].pop();
  assert.equal(input.value, "7");
  assert.match(document.body.textContent, /Could not save: down/);
});

test("a save queued behind another is not called failed: the window waits for it to land", async () => {
  let live = [{ id: "sampler", node: "S", inputs: { steps: 7 }, roles: [{ at: "generation.sampling", input: "steps", label: "Steps" }] }];
  let land;
  const ps = { slots: () => live, activeModules: () => [], useful: () => true, usefulness: () => () => true, currentValues: () => ({}), loading: () => false, loadError: () => null,
    subscribe: () => () => {}, ensureLoaded: async () => {}, saveNotes: () => [],
    save: async (b) => { land = () => { live = [{ ...live[0], inputs: { ...live[0].inputs, ...b.inputs.sampler } }]; }; },     // returns before it lands
    settled: async () => { await new Promise((r) => setTimeout(r, 5)); land(); } };
  const host = document.createElement("div");
  document.body.append(host);
  const toasts = document.querySelectorAll("[class*=toast]").length;
  hub.setup({ host, app: { pipeline: ps, api: { describeNodes: async () => ({ nodes: { S: { widgets: [{ name: "steps", type: "INT", min: 1, max: 100 }] } } }) }, on: () => () => {}, actions: null } });
  await new Promise((r) => setTimeout(r, 0));
  host.querySelector("button").click();
  await new Promise((r) => setTimeout(r, 0));
  const input = [...document.querySelectorAll("input[type=number]")].pop();
  input.value = "30";
  input.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", bubbles: true }));
  await new Promise((r) => setTimeout(r, 20));
  assert.equal(live[0].inputs.steps, 30);
  assert.equal(document.querySelectorAll("[class*=toast]").length, toasts);
});

test("two quick edits of one input: the first is not called failed because the second replaced it", async () => {
  let live = [{ id: "sampler", node: "S", inputs: { steps: 7 }, roles: [{ at: "generation.sampling", input: "steps", label: "Steps" }] }];
  let queued = null;
  const ps = { slots: () => live, activeModules: () => [], useful: () => true, usefulness: () => () => true, currentValues: () => ({}), loading: () => false, loadError: () => null,
    subscribe: () => () => {}, ensureLoaded: async () => {}, saveNotes: () => [],
    save: async (b) => { queued = { ...(queued || {}), ...b.inputs.sampler }; },                 // queued: lands at settle, the newest winning
    settled: async () => { await new Promise((r) => setTimeout(r, 5)); if (queued) { live = [{ ...live[0], inputs: { ...live[0].inputs, ...queued } }]; queued = null; } } };
  const host = document.createElement("div");
  document.body.append(host);
  const toasts = document.querySelectorAll("[class*=toast]").length;
  hub.setup({ host, app: { pipeline: ps, api: { describeNodes: async () => ({ nodes: { S: { widgets: [{ name: "steps", type: "INT", min: 1, max: 100 }] } } }) }, on: () => () => {}, actions: null } });
  await new Promise((r) => setTimeout(r, 0));
  host.querySelector("button").click();
  await new Promise((r) => setTimeout(r, 0));
  const input = [...document.querySelectorAll("input[type=number]")].pop();
  for (const v of ["20", "25"]) { input.value = v; input.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", bubbles: true })); }
  await new Promise((r) => setTimeout(r, 30));
  assert.equal(live[0].inputs.steps, 25);
  assert.equal(document.querySelectorAll("[class*=toast]").length, toasts);
});

test("typing a value back while the change away from it is still saving puts it back", async () => {
  let live = [{ id: "sampler", node: "S", inputs: { steps: 7 }, roles: [{ at: "generation.sampling", input: "steps", label: "Steps" }] }];
  let queued = null;
  const ps = { slots: () => live, activeModules: () => [], useful: () => true, usefulness: () => () => true, currentValues: () => ({}), loading: () => false, loadError: () => null,
    subscribe: () => () => {}, ensureLoaded: async () => {}, saveNotes: () => [],
    save: async (b) => { queued = { ...(queued || {}), ...b.inputs.sampler }; },
    settled: async () => { await new Promise((r) => setTimeout(r, 5)); if (queued) { live = [{ ...live[0], inputs: { ...live[0].inputs, ...queued } }]; queued = null; } } };
  const host = document.createElement("div");
  document.body.append(host);
  hub.setup({ host, app: { pipeline: ps, api: { describeNodes: async () => ({ nodes: { S: { widgets: [{ name: "steps", type: "INT", min: 1, max: 100 }] } } }) }, on: () => () => {}, actions: null } });
  await new Promise((r) => setTimeout(r, 0));
  host.querySelector("button").click();
  await new Promise((r) => setTimeout(r, 0));
  const input = [...document.querySelectorAll("input[type=number]")].pop();
  for (const v of ["20", "7"]) {
    input.value = v;
    input.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", bubbles: true }));
    await new Promise((r) => setTimeout(r, 0));
  }
  await new Promise((r) => setTimeout(r, 20));
  assert.equal(live[0].inputs.steps, 7);
});

test("a sampling setting that could not be saved is said in the window, not only on the Engine page", async () => {
  const mod = { id: "sharpen", category: "sampling", settings: { enabled: { type: "bool", default: false, label: "Adjust detail" } } };
  const ps = { slots: () => [], activeModules: () => [mod], useful: () => true, usefulness: () => () => true, currentValues: () => ({}), loading: () => false, loadError: () => null,
    subscribe: () => () => {}, ensureLoaded: async () => {}, save: async () => {}, setModuleValue: async () => {}, settled: async () => true,
    saveNotes: () => ["Could not save: the server refused this project's saved pipeline"] };
  const host = document.createElement("div");
  document.body.append(host);
  hub.setup({ host, app: { pipeline: ps, api: { describeNodes: async () => ({ nodes: {} }) }, on: () => () => {}, actions: null } });
  await new Promise((r) => setTimeout(r, 0));
  host.querySelector("button").click();
  await new Promise((r) => setTimeout(r, 0));
  const before = document.body.textContent;
  const box = [...document.querySelectorAll("input[type=checkbox], [role=switch]")].pop();
  box.click();
  await new Promise((r) => setTimeout(r, 10));
  assert.match(document.body.textContent.replace(before, ""), /Could not save: the server refused/);
});

test("each sampling module folds into its own section; steps, sampler and scheduler stay on top", async () => {
  const mods = [{ id: "sharpen", title: "Sharpen", category: "sampling", settings: { enabled: { type: "bool", default: false, label: "Adjust detail" } } }, { id: "stas", title: "STAS", category: "sampling", settings: { enabled: { type: "bool", default: false, label: "Spread" } } }];
  const slot = { id: "k", node: "KSampler", inputs: { steps: 20 }, roles: [{ at: "generation.sampling", input: "steps", label: "Steps" }] };
  const ps = { slots: () => [slot], activeModules: () => mods, useful: () => true, usefulness: () => () => true, currentValues: () => ({ stas: { enabled: true } }), loading: () => false, loadError: () => null,
    subscribe: () => () => {}, ensureLoaded: async () => {}, save: async () => {}, setModuleValue: async () => {}, settled: async () => true, saveNotes: () => [] };
  const host = document.createElement("div");
  document.body.append(host);
  hub.setup({ host, app: { pipeline: ps, api: { describeNodes: async () => ({ nodes: { KSampler: { widgets: [{ name: "steps", type: "INT", default: 20 }] } } }) }, on: () => () => {}, actions: null } });
  await new Promise((r) => setTimeout(r, 0));
  host.querySelector("button").click();
  await new Promise((r) => setTimeout(r, 10));
  const heads = [...document.querySelectorAll("details.cx-inset-fold > summary .cx-inset-name, details.cx-inset-fold > summary .cx-inset-sum")].map((x) => x.textContent);
  assert.deepEqual(heads.slice(-4), ["Sharpen", "off", "STAS", "on"]);
});

test("Randomize puts a new random seed into the seed input and stops the fresh seed on every Generate; Use last seed keeps the last one", async () => {
  const slot = { id: "sampler", node: "S", inputs: { steps: 20, seed: 50 }, roles: [{ at: "generation.sampling", input: "steps", label: "Steps" }, { at: "generation.seed", input: "seed", label: "Seed" }] };
  const saved = [], prefs = {};
  const ps = { slots: () => [slot], activeModules: () => [], useful: () => true, usefulness: () => () => true, currentValues: () => ({}), loading: () => false, loadError: () => null,
    subscribe: () => () => {}, ensureLoaded: async () => {}, save: async (b) => { saved.push(b.inputs.sampler.seed); Object.assign(slot.inputs, b.inputs.sampler); } };
  const project = { project: { id: "p" }, pref: (k, d) => (k in prefs ? prefs[k] : d), setPref: (k, v) => { prefs[k] = v; } };
  const api = { describeNodes: async () => ({ nodes: { S: { widgets: [{ name: "steps", type: "INT", min: 1, max: 100 }, { name: "seed", type: "INT", min: 0, max: 9 }] } } }) };
  const host = document.createElement("div");
  document.body.append(host);
  hub.setup({ host, app: { pipeline: ps, api, project, lastRun: { seed: 7 }, on: () => () => {}, actions: null } });
  await new Promise((r) => setTimeout(r, 0));
  host.querySelector("button").click();
  await new Promise((r) => setTimeout(r, 0));
  const press = (label) => [...document.querySelectorAll("button")].find((b) => b.textContent === label).click();
  press("Randomize");
  for (let i = 0; i < 100 && !saved.length; i++) await new Promise((r) => setTimeout(r, 5));      // a loaded machine takes longer than one tick
  assert.equal(prefs.random_seed, false);
  assert.ok(Number.isInteger(saved[0]) && saved[0] >= 0 && saved[0] <= 9, `a seed inside the input's range: ${saved}`);
  press("Use last");
  await new Promise((r) => setTimeout(r, 5));
  assert.equal(saved[saved.length - 1], 7);
});

test("Attention steering offers a single switch and confirms a model-specific reset", async () => {
  const cleared = [], saved = [];
  const m = { id: "attention_steering", title: "Attention steering", category: "sampling", ratingKeys: { "test.safetensors": "model-key" },
    settings: { enabled: { type: "bool", default: false, label: "Attention steering" } } };
  const ps = { slots: () => [{ id: "model", inputs: { denoiser: "test.safetensors" } }], activeModules: () => [m],
    usefulness: () => () => true, currentValues: () => ({}), loading: () => false, loadError: () => null,
    subscribe: () => () => {}, ensureLoaded: async () => {}, setModuleValue: async (...args) => saved.push(args) };
  const host = document.createElement("div");
  document.body.append(host);
  const dispose = hub.setup({ host, app: { pipeline: ps, api: { clearTasteKind: async (...args) => cleared.push(args) }, on: () => () => {}, actions: null } });
  const wait = () => new Promise((r) => setTimeout(r, 10));
  const button = (name) => [...document.querySelectorAll("button")].findLast((el) => el.textContent.trim() === name);
  await wait();
  host.querySelector("button").click();
  await wait();
  assert.ok(button("Delete stored ratings").closest(".cx-toolbar"));
  const section = button("Delete stored ratings").closest("details");
  section.open = true;
  section.querySelector("input[type=checkbox], [role=switch]").click();
  await wait();
  assert.deepEqual(saved, [["attention_steering", "enabled", true]]);
  button("Delete stored ratings").click();
  await wait();
  assert.match(document.body.textContent, /test\.safetensors/);
  assert.equal(cleared.length, 0);
  button("Delete").click();
  await wait();
  assert.deepEqual(cleared, [["model-key", "attention_steering"]]);
  dispose();
});
