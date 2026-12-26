import test from "node:test";
import assert from "node:assert/strict";
import { createDom } from "../../shell/dom.js";
import { setupDom, teardownDom } from "../../composer/tests/_dom.js";

let models;
test.before(async () => { setupDom(); ({ models } = await import("./models.js")); });
test.after(() => teardownDom());
test.afterEach(() => { document.body.replaceChildren(); });

// A kind of module (Sampling, Guidance, ...) is one row on the page; its modules are on the page it opens.
const openKind = async (label) => {
  [...document.body.querySelectorAll(".cx-link")].find((r) => (r.querySelector(".cx-link-label") || {}).textContent === label).click();
  await new Promise((r) => setTimeout(r, 5));
};

test("Refresh and Undo sit above every page: Refresh only with a backend, Undo names the change it takes back", async () => {
  let tools = [], heard, steps = [], phase = "none", undone = 0, asked = 0;
  const slots = [{ id: "sampling", node: "S", inputs: { steps: 12 } }];
  const ps = { slots: () => slots, snapshot: () => ({ slots }), ensureLoaded: async () => {}, subscribe: () => () => {}, modulesById: () => ({ sharp: { title: "Sharpness", settings: { amount: { label: "Amount" } } } }),
    loading: () => false, loadError: () => null, saveNotes: () => [], incomplete: () => [], refused: () => [], queueable: () => true, removedIds: () => [] };
  let step;
  const pipelineHistory = { last: () => steps[steps.length - 1] || null, on: (fn) => { step = fn; return () => {}; }, together: (make) => make(), undo: async () => { undone += 1; steps.pop(); step(); return ""; } };
  const app = { dom: createDom(), pipeline: ps, pipelineHistory, on: (fn) => { heard = fn; return () => {}; }, api: { backend: async () => ({ phase }), describeNodes: async () => { asked += 1; return { nodes: { S: { title: "Sampling", widgets: [{ name: "steps", type: "INT", label: "Steps" }] } } }; } } };
  const page = models(app)({ setTools: (list) => { tools = list; } });
  document.body.append(page.node);
  await new Promise((r) => setTimeout(r, 5));
  const [refresh, undo] = tools.map((t) => t.node);
  assert.deepEqual([refresh.disabled, refresh.title, undo.disabled], [true, "No backend connected", true]);
  assert.match(page.node.textContent, /No backend connected\. Connect one/);
  assert.doesNotMatch(page.node.textContent, /ready to generate/);
  phase = "connected"; heard("backend");
  await new Promise((r) => setTimeout(r, 5));
  assert.match(page.node.textContent, /ready to generate/);
  assert.equal(refresh.disabled, false);
  const before = asked; refresh.click();
  await new Promise((r) => setTimeout(r, 5));
  assert.equal(asked, before + 1);
  steps = [{ changes: [{ module: "sharp", name: "enabled", was: false, now: true }] }, { changes: [{ module: "sharp", name: "amount", was: 0.2, now: 0.5 }] }, { changes: [{ slot: "sampling", name: "steps", was: 8, now: 12 }] }];
  step();
  assert.equal(undo.title, "Undo: Steps, 8 to 12");
  undo.click(); await new Promise((r) => setTimeout(r, 5));
  assert.equal(undo.title, "Undo: Sharpness: Amount, 0.2 to 0.5");
  undo.click(); await new Promise((r) => setTimeout(r, 5));
  assert.equal(undo.title, "Undo: Sharpness, Off to On");
  undo.click(); await new Promise((r) => setTimeout(r, 5));
  assert.deepEqual([undone, undo.disabled], [3, true]);
  assert.doesNotMatch(page.node.textContent, /Revert|Refresh/);
});

test("fields of one group open and close together, closed says what is in it, and a module with no fields shows no Options", async () => {
  const slot = { id: "module.lora", node: "FunUI lora", module: "lora", inputs: { file_1: "style.safetensors", strength_1: 0.5 } }, bare = { id: "module.comp", node: "FunUI comp", module: "comp", inputs: { enabled: true } };
  const widgets = [1, 2].flatMap((n) => [{ name: `file_${n}`, label: "File", type: "COMBO", choices: ["None", "style.safetensors"], default: "None", file: true, group: `LoRA ${n}` }, { name: `strength_${n}`, label: "Strength", type: "FLOAT", default: 1, group: `LoRA ${n}` }]);
  const mods = { lora: { id: "lora", title: "LoRA", category: "model", settings: {} }, comp: { id: "comp", title: "Compile", category: "model", settings: {} } };
  const ps = { slots: () => [slot, bare], snapshot: () => ({ slots: [slot, bare] }), ensureLoaded: async () => {}, subscribe: () => () => {}, loading: () => false, loadError: () => null, saveNotes: () => [], incomplete: () => [], refused: () => [], queueable: () => true,
    modulesById: () => mods, control: () => ({ lora: { controllable: true }, comp: { controllable: true } }), usefulness: () => () => true, isOff: () => false, allOff: () => false, currentValues: () => ({}) };
  const page = models({ dom: createDom(), pipeline: ps, api: { describeNodes: async () => ({ nodes: { "FunUI lora": { title: "LoRA", widgets: [...widgets, { name: "merge", label: "Merge", type: "BOOLEAN" }] }, "FunUI comp": { title: "Compile", widgets: [{ name: "enabled", type: "BOOLEAN", default: true }] } } }) } })();
  document.body.append(page.node);
  await new Promise((r) => setTimeout(r, 5));
  await openKind("LoRA");
  const folds = [...document.querySelectorAll(".cx-inset-fold")];
  assert.deepEqual(folds.map((f) => [f.querySelector(".cx-inset-name").textContent, f.querySelector(".cx-inset-sum").textContent, f.open]), [["LoRA 1", "style.safetensors · 0.5", true], ["LoRA 2", "None", false]]);
  assert.match(folds[1].textContent, /File.*Strength/s);
  document.querySelectorAll(".cx-backdrop, .cx-sheet, .cx-modal").forEach((n) => n.remove());
  await openKind("Compile");
  assert.doesNotMatch(document.body.textContent, /Nothing to configure|Options/);
});

test("a node the server says needs something shows the orange dot, whichever way the message names it", async () => {
  const slots = [{ id: "model", node: "L", inputs: { ckpt_name: "" } }, { id: "s", node: "S", inputs: {}, roles: [{ at: "project.video", input: "amount", label: "Length" }] }];
  const ps = { slots: () => slots, snapshot: () => ({ slots }), ensureLoaded: async () => {}, subscribe: () => () => {}, restore: async () => ({ refused: [] }),
    loading: () => false, loadError: () => null, saveNotes: () => [], incomplete: () => ["model.ckpt_name is '', which is not one of: a", "Length is 5000, above the largest 4096 it takes"],
    refused: () => [], queueable: () => false, removedIds: () => [], offered: () => [] };
  const page = models({ dom: createDom(), pipeline: ps, api: { describeNodes: async () => ({ nodes: { L: { widgets: [] }, S: { widgets: [] } } }) } })();
  document.body.append(page.node);
  await new Promise((r) => setTimeout(r, 0));
  const dots = [...page.node.querySelectorAll(".cx-link[data-link]")];
  assert.equal(dots.length, 2);
  assert.ok(dots.every((d) => d.classList.contains("cx-link-tone-danger")));
});

test("a file input nothing has chosen shows “choose”, not the first file, and the one file can be picked", async () => {
  const { widgetControl } = await import("./models.js");
  const picked = [];
  const ctl = widgetControl({ name: "model_name", type: "COMBO", choices: ["only.safetensors"] }, undefined, (v) => picked.push(v));
  const select = ctl.node.querySelector("select") || ctl.node;
  assert.equal(select.value, "");
  select.value = "only.safetensors";
  select.dispatchEvent(new Event("change", { bubbles: true }));
  assert.deepEqual(picked, ["only.safetensors"]);
});

test("a slot that may stay empty offers the blank choice, and picking it clears the slot", async () => {
  const { widgetControl } = await import("./models.js");
  const picked = [];
  const ctl = widgetControl({ name: "clip_name2", type: "COMBO", choices: ["", "a.safetensors"] }, "a.safetensors", (v) => picked.push(v));
  const select = ctl.node.querySelector("select") || ctl.node;
  select.value = "";
  select.dispatchEvent(new Event("change", { bubbles: true }));
  assert.deepEqual(picked, [""]);
  const empty = widgetControl({ name: "clip_name2", type: "COMBO", choices: ["", "a.safetensors"] }, "", () => {});
  assert.equal([...(empty.node.querySelector("select") || empty.node).options].filter((o) => o.value === "").length, 1, "one blank choice, not two");
});

test("the simple view shows only nodes that ask for a choice (files, sampler, broken)", async () => {
  globalThis.localStorage = window.localStorage; localStorage.clear();
  const slots = [{ id: "m", node: "FunUIDiffusionModelLoader", group: "Loaders", inputs: { model_name: "h3.safetensors" } },
    { id: "k", node: "FunUISampler", group: "Sampling", inputs: { steps: 8 } },
    { id: "pm", node: "FunUIPromptMarkup", group: "Prompt", inputs: { text: "" } }];
  const ps = { slots: () => slots, snapshot: () => ({ slots }), ensureLoaded: async () => {}, subscribe: () => () => {}, restore: async () => ({ refused: [] }),
    loading: () => false, loadError: () => null, saveNotes: () => [], incomplete: () => [], refused: () => [], queueable: () => true, removedIds: () => [], offered: () => [] };
  const nodes = { FunUIDiffusionModelLoader: { widgets: [{ name: "model_name", type: "COMBO", choices: ["h3.safetensors"] }] },
    FunUISampler: { widgets: [{ name: "steps", type: "INT" }] }, FunUIPromptMarkup: { widgets: [{ name: "text", type: "STRING" }] } };
  const page = models({ dom: createDom(), pipeline: ps, api: { describeNodes: async () => ({ nodes }) } })();
  document.body.append(page.node);
  await new Promise((r) => setTimeout(r, 0));
  const cards = () => [...page.node.querySelectorAll(".cx-link[data-link] .cx-link-label")].map((n) => n.textContent).join("|");
  assert.equal(page.node.querySelectorAll(".cx-link[data-link]").length, 2, cards());
  assert.ok(!/Show every node|Add a node|Export settings/.test(document.body.textContent), "v6 has no nodes to add, and no settings card to export");
  page.node.remove(); document.body.replaceChildren(); localStorage.clear(); delete globalThis.localStorage;
});

test("a problem that names no slot first (a loop) still shows its nodes in the simple view, and says its words", async () => {
  const slots = [{ id: "a", node: "PlumbA", inputs: {} }, { id: "b", node: "PlumbB", inputs: {} }, { id: "c", node: "PlumbC", inputs: {} }];
  const ps = { slots: () => slots, snapshot: () => ({ slots }), ensureLoaded: async () => {}, subscribe: () => () => {}, restore: async () => ({ refused: [] }),
    loading: () => false, loadError: () => null, saveNotes: () => [], incomplete: () => ["a feeds b feeds a: a slot cannot end up feeding itself"],
    refused: () => [], queueable: () => false, removedIds: () => [], offered: () => [] };
  const nodes = { PlumbA: { widgets: [] }, PlumbB: { widgets: [] }, PlumbC: { widgets: [] } };
  const page = models({ dom: createDom(), pipeline: ps, api: { describeNodes: async () => ({ nodes }) } })();
  document.body.append(page.node);
  await new Promise((r) => setTimeout(r, 0));
  assert.equal(page.node.querySelectorAll(".cx-link[data-link]").length, 2, "a and b, not c");
  assert.match(document.body.textContent, /cannot end up feeding itself/);
  page.node.remove(); document.body.replaceChildren();
});

test("a field still on screen for a node that was swapped away does not put its value on the new node", async () => {
  let slots = [{ id: "k", node: "FunUISampler", inputs: { steps: 8 } }];
  const saved = [];
  const ps = { slots: () => slots, snapshot: () => ({ slots }), ensureLoaded: async () => {}, subscribe: () => () => {}, restore: async () => ({ refused: [] }),
    save: async (b) => { saved.push(b); }, loading: () => false, loadError: () => null, saveNotes: () => [], incomplete: () => [], refused: () => [],
    queueable: () => true, removedIds: () => [], offered: () => [] };
  const nodes = { FunUISampler: { widgets: [{ name: "steps", type: "INT", min: 1, max: 100 }] }, Other: { widgets: [] } };
  const page = models({ dom: createDom(), pipeline: ps, api: { describeNodes: async () => ({ nodes }), packProviders: async () => ({}) } })();
  document.body.append(page.node);
  await new Promise((r) => setTimeout(r, 0));
  page.node.querySelector(".cx-link[data-link]").click();                    // open it
  const field = document.body.querySelector("input[type=number]");
  slots = [{ id: "k", node: "Other", inputs: {} }];                     // the swap's answer lands; the field stays
  field.value = "20";
  field.dispatchEvent(new window.Event("change", { bubbles: true }));
  await new Promise((r) => setTimeout(r, 0));
  assert.deepEqual(saved, []);
  assert.match(document.body.textContent, /replaced meanwhile: the value was not kept/);
  page.node.remove(); document.body.replaceChildren();
});

test("a field that belongs to a module is left out without that module, and greyed out while it is off", async () => {
  const widgets = [{ name: "lora_name", type: "COMBO", choices: ["a"] }, { name: "apply_to_stage", type: "COMBO", choices: ["Both", "First", "Second"], needs_module: ["two_stage"] }];
  const draw = async (state) => {
    const slots = [{ id: "lora", node: "XLoader", inputs: { lora_name: "a", apply_to_stage: "Both" } }];
    const ps = { slots: () => slots, snapshot: () => ({ slots }), ensureLoaded: async () => {}, subscribe: () => () => {}, restore: async () => ({ refused: [] }),
      loading: () => false, loadError: () => null, saveNotes: () => [], incomplete: () => [], refused: () => [], queueable: () => true, removedIds: () => [], offered: () => [], moduleState: () => state };
    const page = models({ dom: createDom(), pipeline: ps, api: { describeNodes: async () => ({ nodes: { XLoader: { widgets } } }) } })();
    document.body.append(page.node);
    await new Promise((r) => setTimeout(r, 0));
    const tile = page.node.querySelector(".cx-link[data-link]"); if (tile) tile.click();
    await new Promise((r) => setTimeout(r, 0));
    const row = document.body.querySelector('[data-setting="lora.apply_to_stage"]'), found = row && row.querySelector("select").disabled;
    page.node.remove(); document.body.replaceChildren();
    return found;
  };
  assert.equal(await draw("on"), false, "can be picked");
  assert.equal(await draw("off"), true, "in its place, greyed out");
  assert.equal(await draw("absent"), null, "not there at all");
});

test("the Veda predictor row appears only for method veda with no file, names the licence beside the buttons, and downloads only on a click", async () => {
  const widgets = [{ name: "sla", type: "BOOLEAN" }, { name: "sla_method", type: "COMBO", choices: ["sla", "veda"], shows: [{ input: "sla", when: [true] }] },
    { name: "veda_predictor", type: "COMBO", choices: ["auto"], shows: [{ input: "sla", when: [true] }, { input: "sla_method", when: ["veda"] }] },
    { name: "after_it", type: "INT", min: 0, max: 9, default: 1 }];
  const state = { files: [], license: { name: "MiniMax H3 Community License", url: "https://huggingface.co/x/blob/main/LICENSE" },
    models: [{ id: "t2va", title: "T2VA / FL2VA", hint: "text", file: "a.safetensors", size: 275415648, state: "absent", done: 0, error: "" },
             { id: "r2va", title: "R2VA", hint: "refs", file: "b.safetensors", size: 275415752, state: "absent", done: 0, error: "" }] };
  const asked = [], fetched = [];
  const open = async (inputs) => {
    const slots = [{ id: "model", node: "FunUIDiffusionModelLoader", inputs }];
    const ps = { slots: () => slots, snapshot: () => ({ slots }), ensureLoaded: async () => {}, subscribe: () => () => {}, restore: async () => ({ refused: [] }),
      loading: () => false, loadError: () => null, saveNotes: () => [], incomplete: () => [], refused: () => [], queueable: () => true, removedIds: () => [], offered: () => [] };
    const api = { describeNodes: async () => ({ nodes: { FunUIDiffusionModelLoader: { widgets } } }), packProviders: async () => ({}),
      vedaState: async () => { asked.push(1); return state; }, vedaDownload: async (id) => { fetched.push(id); state.models[0].state = "downloading"; return { started: true }; } };
    const page = models({ dom: createDom(), pipeline: ps, api })();
    document.body.append(page.node);
    await new Promise((r) => setTimeout(r, 0));
    page.node.querySelector(".cx-link[data-link]").click();
    await new Promise((r) => setTimeout(r, 5));
    return page;
  };
  let page = await open({ sla: true, sla_method: "sla" });
  assert.equal(asked.length, 0, "no other method asks, or shows anything");
  assert.doesNotMatch(document.body.textContent, /Veda needs its predictor/);
  page.node.remove(); document.body.replaceChildren();
  page = await open({ sla: true, sla_method: "veda" });
  assert.match(document.body.textContent, /needs a predictor file/);
  const text = document.body.textContent;
  assert.ok(text.indexOf("Veda predictor") < text.indexOf("needs a predictor file") && text.indexOf("needs a predictor file") < text.indexOf("After it"),
    "the download sits right under the predictor selector, before the next field, not at the bottom of the page");
  assert.match(document.body.textContent, /By downloading you accept the MiniMax H3 Community License/);
  assert.match(document.body.textContent, /275 MB|263 MB/);
  assert.deepEqual(fetched, [], "looking never downloads");
  [...document.body.querySelectorAll("button")].find((b) => b.textContent === "Download").click();
  await new Promise((r) => setTimeout(r, 5));
  assert.deepEqual(fetched, ["t2va"]);
  assert.ok([...document.body.querySelectorAll("button")].every((b) => b.textContent !== "Download" || b.disabled), "one download at a time");
  state.files = ["a.safetensors"]; state.models[0].state = "ready"; state.models[1].state = "absent";
  page.node.remove(); document.body.replaceChildren();
  page = await open({ sla: true, sla_method: "veda" });
  const buttons = () => [...document.body.querySelectorAll("button")].map((b) => b.textContent);
  assert.doesNotMatch(document.body.textContent, /needs a predictor file/);
  assert.deepEqual(buttons().filter((t) => /Installed|Download/.test(t)), ["Download"], "one installed: only the missing one is offered");
  assert.match(document.body.textContent, /By downloading you accept/, "the licence stays while a button is shown");
  page.node.remove(); document.body.replaceChildren();
  state.files = ["a.safetensors", "b.safetensors"]; state.models[1].state = "ready";
  page = await open({ sla: true, sla_method: "veda" });
  assert.doesNotMatch(document.body.textContent, /Installed|Download|By downloading|needs a predictor file/, "both installed: nothing to offer, so nothing is shown");
  page.node.remove(); document.body.replaceChildren();
});

test("a redrawn Veda row paints the last answer at once, so it does not empty and fill again", async () => {
  const widgets = [{ name: "sla", type: "BOOLEAN" }, { name: "sla_method", type: "COMBO", choices: ["sla", "veda"], shows: [{ input: "sla", when: [true] }] },
    { name: "veda_predictor", type: "COMBO", choices: ["auto"], shows: [{ input: "sla", when: [true] }, { input: "sla_method", when: ["veda"] }] }];
  const state = { files: [], license: { name: "MiniMax H3 Community License", url: "https://x/LICENSE" },
    models: [{ id: "t2va", title: "T2VA / FL2VA", hint: "", file: "a", size: 275415648, state: "absent", done: 0, error: "" },
             { id: "r2va", title: "R2VA", hint: "", file: "b", size: 275415752, state: "absent", done: 0, error: "" }] };
  let hang = false;
  const slots = [{ id: "model", node: "FunUIDiffusionModelLoader", inputs: { sla: true, sla_method: "veda" } }];
  const ps = { slots: () => slots, snapshot: () => ({ slots }), ensureLoaded: async () => {}, subscribe: () => () => {}, restore: async () => ({ refused: [] }),
    loading: () => false, loadError: () => null, saveNotes: () => [], incomplete: () => [], refused: () => [], queueable: () => true, removedIds: () => [], offered: () => [] };
  const api = { describeNodes: async () => ({ nodes: { FunUIDiffusionModelLoader: { widgets } } }), packProviders: async () => ({}),
    vedaState: () => (hang ? new Promise(() => {}) : Promise.resolve(state)) };
  const page = models({ dom: createDom(), pipeline: ps, api })();
  document.body.append(page.node);
  await new Promise((r) => setTimeout(r, 0));
  page.node.querySelector(".cx-link[data-link]").click();
  await new Promise((r) => setTimeout(r, 5));
  assert.match(document.body.textContent, /By downloading you accept/);
  hang = true;                                                                  // the server is slow now: a redraw must not wait for it
  [...document.body.querySelectorAll("button")].find((b) => b.textContent === "Done").click();
  page.node.querySelector(".cx-link[data-link]").click();
  assert.match(document.body.textContent, /By downloading you accept/, "painted from the last answer, in the same tick");
  page.node.remove(); document.body.replaceChildren();
});

test("a module that brings a node shows it inside the module's window, not as a part of its own", async () => {
  const slots = [{ id: "m", node: "FunUIDiffusionModelLoader", group: "Loaders", inputs: { model_name: "h3.safetensors" } },
    { id: "lora", node: "FunUILoraLoader", group: "Sampling", station: true, module: "lora", inputs: { lora_name: "" } }];
  const mod = { id: "lora", title: "LoRA", category: "conditioning", settings: {} };
  const ps = { slots: () => slots, snapshot: () => ({ slots }), ensureLoaded: async () => {}, subscribe: () => () => {}, restore: async () => ({ refused: [] }),
    loading: () => false, loadError: () => null, saveNotes: () => [], incomplete: () => [], refused: () => [], queueable: () => true, removedIds: () => [], offered: () => [],
    modulesById: () => ({ lora: mod }), control: () => ({ lora: { controllable: true } }), usefulness: () => () => true, isOff: () => false, allOff: () => false,
    currentValues: () => ({}), setOff: async () => {}, setAllOff: async () => {}, refreshControl: async () => {} };
  const nodes = { FunUIDiffusionModelLoader: { widgets: [{ name: "model_name", type: "COMBO", choices: ["h3.safetensors"] }] },
    FunUILoraLoader: { widgets: [{ name: "lora_name", type: "COMBO", choices: ["a.safetensors"] }] } };
  const page = models({ dom: createDom(), pipeline: ps, api: { describeNodes: async () => ({ nodes }) } })();
  document.body.append(page.node);
  await new Promise((r) => setTimeout(r, 5));
  await openKind("Conditioning");
  const parts = [...page.node.querySelectorAll(".cx-link[data-link] .cx-link-label")].map((n) => n.textContent).join("|");
  assert.ok(!/Lora/i.test(parts), `the LoRA node is not listed as a part: ${parts}`);
  const row = [...document.body.querySelectorAll(".cx-link")].find((b) => /LoRA/.test(b.textContent));
  assert.ok(row, "the module has its own row");
  assert.match(row.textContent, /not set/, "the row says what the module's node still needs");
  row.click();
  await new Promise((r) => setTimeout(r, 5));
  const win = [...document.body.querySelectorAll(".cx-modal")].pop();
  assert.ok(win, "the module's window is open");
  assert.equal(win.querySelectorAll("input[role=switch]").length, 1, "its switch is in the window");
  assert.match(win.textContent, /Options/, "the node's files have their own group");
  assert.match(win.textContent, /LoRA name/, "its file choice is in the module's window, not only in the list behind it");
  page.node.remove(); document.body.replaceChildren();
});

test("modules of one family are one row that opens the list of them", async () => {
  const mods = { a: { id: "a", title: "Taste slider", category: "guidance", family: "Taste", settings: {} }, b: { id: "b", title: "Taste attention", category: "guidance", family: "Taste", settings: {} },
    c2: { id: "c2", title: "Momentum guidance", category: "guidance", settings: {} }, d: { id: "d", title: "Lone", category: "guidance", family: "Alone", settings: {} } };
  const ps = { slots: () => [], snapshot: () => ({ slots: [] }), ensureLoaded: async () => {}, subscribe: () => () => {}, restore: async () => ({ refused: [] }),
    loading: () => false, loadError: () => null, saveNotes: () => [], incomplete: () => [], refused: () => [], queueable: () => true, removedIds: () => [], offered: () => [],
    modulesById: () => mods, control: () => ({ a: { controllable: true }, b: { controllable: true }, c2: { controllable: true }, d: { controllable: true } }), usefulness: () => () => true,
    isOff: (id) => id === "b", allOff: () => false, currentValues: () => ({}), setOff: async () => {}, setAllOff: async () => {}, refreshControl: async () => {} };
  const page = models({ dom: createDom(), pipeline: ps, api: { describeNodes: async () => ({ nodes: {} }) } })();
  document.body.append(page.node);
  await new Promise((r) => setTimeout(r, 5));
  await openKind("Guidance");
  const labels = () => [...document.body.querySelectorAll(".cx-link .cx-link-label")].map((n) => n.textContent);
  assert.ok(labels().includes("Taste") && !labels().includes("Taste slider"), `the two Taste modules are one row: ${labels()}`);
  assert.ok(labels().includes("Lone"), "a family of one stays a plain row");
  const row = [...document.body.querySelectorAll(".cx-link")].find((b) => /^Taste/.test(b.textContent));
  assert.match(row.textContent, /1 of 2 on/);
  row.click();
  await new Promise((r) => setTimeout(r, 5));
  assert.match(document.body.textContent, /Taste slider/);
  assert.match(document.body.textContent, /Taste attention/);
  const inside = [...document.querySelectorAll(".cx-link[data-link], .cx-link")].filter((r) => /Taste (slider|attention)/.test(r.textContent));
  assert.match(inside[0].textContent, /On$/, `an active module says On: ${inside.map((r) => r.textContent)}`);
  assert.match(inside[inside.length - 1].textContent, /Taste attention.*Off/, "the one switched off sits last");
  page.node.remove(); document.body.replaceChildren();
});

test("numbered parts of one kind (reference_1, reference_2) are one row that opens the list", async () => {
  globalThis.localStorage = window.localStorage; localStorage.clear();
  const slots = [{ id: "reference_1", node: "Ref", group: "Preparation", inputs: { media_id: "" } }, { id: "reference_2", node: "Ref", group: "Preparation", inputs: { media_id: "" } },
    { id: "prompt", node: "P", group: "Preparation", inputs: {} }];
  const ps = { slots: () => slots, snapshot: () => ({ slots }), ensureLoaded: async () => {}, subscribe: () => () => {}, restore: async () => ({ refused: [] }),
    loading: () => false, loadError: () => null, saveNotes: () => [], incomplete: () => [], refused: () => [], queueable: () => true, removedIds: () => [], offered: () => [] };
  const pick = { widgets: [{ name: "media_id", type: "COMBO", choices: ["a.safetensors"] }] };      // a file to pick: these parts ask for a choice, so they are listed
  const nodes = { Ref: pick, P: pick };
  const page = models({ dom: createDom(), pipeline: ps, api: { describeNodes: async () => ({ nodes }) } })();
  document.body.append(page.node);
  await new Promise((r) => setTimeout(r, 5));
  const rows = () => [...page.node.querySelectorAll(".cx-link[data-link], .cx-link .cx-link-value")].length;
  const labels = [...page.node.querySelectorAll(".cx-link .cx-link-label")].map((n) => n.textContent);
  assert.ok(labels.some((l) => /^Ref/.test(l)) && !labels.some((l) => /_\d|\b[12]$/.test(l)) , `one row for the references: ${labels}`);
  assert.equal(page.node.querySelectorAll(".cx-link[data-link]").length, 1, "only the prompt keeps a row of its own");
  const fold = [...page.node.querySelectorAll(".cx-link")].find((b) => /2 parts/.test(b.textContent));
  assert.ok(fold, "the folded row counts its parts");
  fold.click();
  await new Promise((r) => setTimeout(r, 5));
  assert.equal(document.body.querySelectorAll(".cx-modal .cx-link[data-link]").length, 2, "both parts are listed in its window");
  page.node.remove(); document.body.replaceChildren(); localStorage.clear(); delete globalThis.localStorage;
});

test("search finds a module by name, family and the name of one of its settings, and reveal opens its page", async () => {
  const { moduleRows } = await import("./modulelist.js");
  const mods = { sla: { id: "sla", title: "SLA attention", category: "sampling", family: "Attention", settings: { topk: { label: "Keep share", type: "float", default: 0.5 } } },
    other: { id: "other", title: "Other thing", category: "post", settings: {} } };
  const ps = { slots: () => [], snapshot: () => ({ slots: [] }), ensureLoaded: async () => {}, subscribe: () => () => {}, restore: async () => ({ refused: [] }),
    loading: () => false, loadError: () => null, saveNotes: () => [], incomplete: () => [], refused: () => [], queueable: () => true, removedIds: () => [], offered: () => [],
    modulesById: () => mods, control: () => ({ sla: { controllable: true }, other: { controllable: true } }), usefulness: () => () => true,
    isOff: () => false, allOff: () => false, currentValues: () => ({}), setOff: async () => {}, setAllOff: async () => {}, refreshControl: async () => {} };
  const app = { dom: createDom(), pipeline: ps, api: { describeNodes: async () => ({ nodes: {} }) } };
  const finder = moduleRows(app, () => {});
  assert.deepEqual(finder.find("sla").map((h) => h.id), ["sla", "sla|topk"], "the module, and its setting by the module's id");
  assert.deepEqual(finder.find("attention").map((h) => h.id), ["sla"], "by family");
  assert.deepEqual(finder.find("keep share").map((h) => h.id), ["sla|topk"], "a setting is found by its own name, not through its module");
  assert.equal(finder.find("keep share")[0].hint, "SLA attention · Sampling", "and says where it lives");
  assert.deepEqual(finder.find("nothing like it"), []);
  assert.deepEqual(finder.find("disable all").map((h) => h.label), ["Disable all enhancements"]);
  const page = models(app)();
  document.body.append(page.node);
  await new Promise((r) => setTimeout(r, 5));
  page.reveal("sla|topk");
  await new Promise((r) => setTimeout(r, 120));
  assert.ok(document.body.querySelector('[data-setting="sla.enabled"]'), "its own page is open");
  const row = document.body.querySelector('[data-setting="sla.topk"]');
  assert.ok(row && row.classList.contains("cx-found"), "the setting's row is marked");
  const again = row.cloneNode(true); again.classList.remove("cx-found"); row.replaceWith(again);
  await new Promise((r) => setTimeout(r, 5));
  assert.ok(again.classList.contains("cx-found"), "and so is the row that a redraw puts in its place");
  page.node.remove(); document.body.replaceChildren();
});

test("a module that lives on this computer (the Taste key) is listed with its settings and no on/off switch", async () => {
  const mods = { taste: { id: "taste", title: "Taste key", category: "system", settings: { key: { type: "text", default: "", label: "Taste key" }, freeze: { type: "bool", default: false, label: "Freeze learning" } } } };
  const ps = { slots: () => [], snapshot: () => ({ slots: [] }), ensureLoaded: async () => {}, subscribe: () => () => {}, restore: async () => ({ refused: [] }),
    loading: () => false, loadError: () => null, saveNotes: () => [], incomplete: () => [], refused: () => [], queueable: () => true, removedIds: () => [], offered: () => [],
    modulesById: () => mods, control: () => ({}), usefulness: () => () => true, isOff: () => false, allOff: () => false,
    currentValues: () => ({ taste: { key: "style", freeze: true } }), setOff: async () => {}, setAllOff: async () => {}, setModuleValue: async () => {}, refreshControl: async () => {} };
  const page = models({ dom: createDom(), pipeline: ps, api: { describeNodes: async () => ({ nodes: {} }) } })();
  document.body.append(page.node);
  await new Promise((r) => setTimeout(r, 5));
  await openKind("System");
  const row = [...document.body.querySelectorAll(".cx-link")].find((r) => /Taste key/.test(r.textContent));
  assert.ok(row, "the Taste key is listed");
  assert.match(row.textContent, /style · Freeze learning/, "its row says what it holds");
  row.click();
  await new Promise((r) => setTimeout(r, 5));
  assert.match(document.body.textContent, /Freeze learning/);
  assert.ok(!/Use Taste key/.test(document.body.textContent), "no on/off switch");
  page.node.remove(); document.body.replaceChildren();
});

test("Continuity settings that live in Project do not leave an empty Models & Pipeline section", async () => {
  const { moduleRows } = await import("./modulelist.js");
  const continuity = { id: "continuity", title: "Continuity", category: "continuity", settings: {
    carry: { home: "project" }, tail_video: { home: "project" }, tail_audio: { home: "project" },
  } };
  const ps = { modulesById: () => ({ continuity }), control: () => ({}), usefulness: () => () => true, currentValues: () => ({}) };
  const rows = moduleRows({ pipeline: ps, api: {} }, () => {});
  assert.deepEqual(rows.groups(), []);
  assert.deepEqual(rows.find("continuity"), []);
});

test("a module reads On only when it runs: its own switch and the project's must both be on", async () => {
  const mods = { a: { id: "a", title: "Alpha", category: "sampling", settings: { enabled: { type: "bool", default: false } } },
    b: { id: "b", title: "Beta", category: "sampling", settings: { enabled: { type: "bool", default: true } } },
    d: { id: "d", title: "Delta", category: "sampling", settings: { enabled: { type: "bool", default: true } } } };
  const ps = { slots: () => [], snapshot: () => ({ slots: [] }), ensureLoaded: async () => {}, subscribe: () => () => {}, restore: async () => ({ refused: [] }),
    loading: () => false, loadError: () => null, saveNotes: () => [], incomplete: () => [], refused: () => [], queueable: () => true, removedIds: () => [], offered: () => [],
    modulesById: () => mods, control: () => ({ a: { controllable: true }, b: { controllable: true }, d: { controllable: true } }), usefulness: () => () => true,
    isOff: (id) => id === "d", allOff: () => false, currentValues: () => ({ a: { enabled: false }, b: { enabled: true }, d: { enabled: true } }),
    setOff: async () => {}, setAllOff: async () => {}, refreshControl: async () => {} };
  const page = models({ dom: createDom(), pipeline: ps, api: { describeNodes: async () => ({ nodes: {} }) } })();
  document.body.append(page.node);
  await new Promise((r) => setTimeout(r, 5));
  await openKind("Sampling");
  const rows = [...document.body.querySelectorAll(".cx-link")].map((r) => r.textContent);
  assert.deepEqual(rows.filter((t) => /Alpha|Beta|Delta/.test(t)), ["BetaOn", "AlphaOff", "DeltaOff"]);
  page.node.remove(); document.body.replaceChildren();
});

test("an add-on that is not on the backend has an Install button, and Try again with the reason after a failed install", async () => {
  const ps = { slots: () => [], snapshot: () => ({ slots: [] }), ensureLoaded: async () => {}, subscribe: () => () => {}, restore: async () => ({ refused: [] }),
    loading: () => false, loadError: () => null, saveNotes: () => [], incomplete: () => [], refused: () => [], queueable: () => true, removedIds: () => [], offered: () => [],
    modulesById: () => ({}), control: () => ({}), usefulness: () => () => true, isOff: () => false, allOff: () => false,
    currentValues: () => ({}), setOff: async () => {}, setAllOff: async () => {}, refreshControl: async () => {} };
  const calls = [];
  const api = { describeNodes: async () => ({ nodes: {} }), addons: async () => [{ id: "codec_pruning", title: "Codec pruning", hint: "Prunes reference rows.", state: "available", failed: "pip could not build the wheel" }],
    setAddon: async (id, on) => { calls.push([id, on]); return [{ id, title: "Codec pruning", state: "pending", installing: true }]; } };
  const page = models({ dom: createDom(), pipeline: ps, api })();
  document.body.append(page.node);
  await new Promise((r) => setTimeout(r, 10));
  await openKind("Other");
  [...document.body.querySelectorAll(".cx-link")].find((r) => /Codec pruning/.test(r.textContent)).click();
  await new Promise((r) => setTimeout(r, 5));
  assert.match(document.body.textContent, /pip could not build the wheel/);
  [...document.querySelectorAll("button")].find((b) => b.textContent === "Try again").click();
  await new Promise((r) => setTimeout(r, 5));
  assert.deepEqual(calls, [["codec_pruning", true]]);
  page.node.remove(); document.body.replaceChildren();
});

test("a module that comes with an add-on not yet on the backend opens on an Install button, not on a switch that does nothing", async () => {
  const mods = { codec_pruning: { id: "codec_pruning", title: "Codec pruning", category: "sampling", settings: { clip_drop: { type: "float", default: 0.7 } } } };
  const ps = { slots: () => [], snapshot: () => ({ slots: [] }), ensureLoaded: async () => {}, subscribe: () => () => {}, restore: async () => ({ refused: [] }),
    loading: () => false, loadError: () => null, saveNotes: () => [], incomplete: () => [], refused: () => [], queueable: () => true, removedIds: () => [], offered: () => [],
    modulesById: () => mods, control: () => ({ codec_pruning: { controllable: true } }), usefulness: () => () => true, isOff: () => false, allOff: () => false,
    currentValues: () => ({}), setOff: async () => {}, setAllOff: async () => {}, refreshControl: async () => {} };
  const calls = [];
  const api = { describeNodes: async () => ({ nodes: {} }), addons: async () => [{ id: "codec_pruning", title: "Codec pruning", hint: "Needs a wheel.", state: "available" }],
    setAddon: async (id, on) => { calls.push([id, on]); return [{ id, title: "Codec pruning", state: "pending", installing: true }]; } };
  const page = models({ dom: createDom(), pipeline: ps, api })();
  document.body.append(page.node);
  await new Promise((r) => setTimeout(r, 10));
  await openKind("Sampling");
  const row = [...document.body.querySelectorAll(".cx-link")].find((r) => /Codec pruning/.test(r.textContent));
  assert.match(row.textContent, /Not installed/);
  row.click();
  await new Promise((r) => setTimeout(r, 5));
  [...document.querySelectorAll("button")].find((b) => b.textContent === "Install").click();
  await new Promise((r) => setTimeout(r, 5));
  assert.deepEqual(calls, [["codec_pruning", true]]);
  page.node.remove(); document.body.replaceChildren();
});

test("a size the project owns shows the project's value and an edit writes the project, not only the step", async () => {
  const slots = [{ id: "s", node: "SizeLoader", group: "Loaders", inputs: { width: 512 }, roles: [{ at: "project.video", input: "width", label: "Width" }] }];
  const saved = [], fields = [], videos = [];
  const ps = { slots: () => slots, snapshot: () => ({ slots }), ensureLoaded: async () => {}, subscribe: () => () => {}, restore: async () => ({ refused: [] }),
    loading: () => false, loadError: () => null, saveNotes: () => [], incomplete: () => [], refused: () => [], queueable: () => false, removedIds: () => [], offered: () => [],
    save: async (b) => { saved.push(b); } };
  const project = { project: {}, video: { width: 768 }, setField: (k, v) => fields.push([k, v]), setVideo: (k, v) => videos.push([k, v]) };
  const page = models({ dom: createDom(), pipeline: ps, project, api: { describeNodes: async () => ({ nodes: { SizeLoader: { widgets: [{ name: "pick", type: "COMBO", choices: ["a", "b"] }, { name: "width", type: "INT", default: 64 }] } } }) } })();
  document.body.append(page.node);
  await new Promise((r) => setTimeout(r, 0));
  const links = [...page.node.querySelectorAll(".cx-link[data-link]")];
  (links.find((l) => /S/.test(l.textContent)) || links[0]).click();
  await new Promise((r) => setTimeout(r, 0));
  const box = document.body.querySelector("input[type=number], input[inputmode], .cx-number input, input:not([type=checkbox])");
  assert.ok(box, "the width row is drawn");
  assert.equal(String(box.value).replace(/\D/g, ""), "768");
  box.value = "896";
  box.dispatchEvent(new Event("change", { bubbles: true }));
  await new Promise((r) => setTimeout(r, 0));
  assert.deepEqual(videos, [["width", 896]]);
});

test("search offers the settings the module's page draws, greyed ones too, and none hidden by another setting", async () => {
  const { moduleRows } = await import("./modulelist.js");
  const mods = { a: { id: "a", title: "Alpha", category: "sampling", settings: { mode: { label: "Mode", type: "text", default: "x" }, deep: { label: "Deep strength", type: "float", default: 1, when: { mode: "y" } } } },
    b: { id: "b", title: "Beta", category: "sampling", settings: { power: { label: "Power", type: "float", default: 1 } } } };
  const ps = { modulesById: () => mods, control: () => ({ a: { controllable: true }, b: { controllable: true } }), usefulness: () => () => true,
    isOff: (id) => id === "b", allOff: () => false, currentValues: () => ({ a: { mode: "x" } }) };
  const finder = moduleRows({ dom: createDom(), pipeline: ps, api: {} }, () => {});
  assert.deepEqual(finder.find("strength").map((h) => h.id), [], "a setting hidden by the mode is not offered");
  assert.deepEqual(finder.find("power").map((h) => h.id), ["b|power"], "a switched-off module draws its settings greyed out");
  assert.deepEqual(finder.find("mode").map((h) => h.id), ["a|mode"]);
});

test("search finds the fields of the pipeline's parts and opens the part at that field", async () => {
  const { moduleRows } = await import("./modulelist.js"), { partFields } = await import("./partfields.js");
  const group = (n) => [{ name: `file_${n}`, label: "File", type: "COMBO", file: true, choices: ["None"], default: "None", group: `LoRA ${n}` }, { name: `strength_${n}`, label: "Strength", type: "FLOAT", default: 1, group: `LoRA ${n}` }];
  const nodes = { "FunUI Model": { title: "Model", widgets: [{ name: "denoiser", type: "COMBO", choices: ["a.safetensors"] }, { name: "weights", type: "COMBO", choices: ["stored"] }] }, "FunUI lora": { title: "LoRA", widgets: [...group(1), ...group(2)] } };
  const slots = [{ id: "model", node: "FunUI Model", inputs: {} }, { id: "module.lora", module: "lora", node: "FunUI lora", inputs: {} }];
  const mods = { lora: { id: "lora", title: "LoRA", category: "model", settings: {} } };
  const ps = { slots: () => slots, snapshot: () => ({ slots }), ensureLoaded: async () => {}, subscribe: () => () => {}, restore: async () => ({ refused: [] }),
    loading: () => false, loadError: () => null, saveNotes: () => [], incomplete: () => [], refused: () => [], queueable: () => true, removedIds: () => [], offered: () => [],
    modulesById: () => mods, control: () => ({ lora: { controllable: true } }), usefulness: () => () => true, isOff: () => false, allOff: () => false, currentValues: () => ({}), setAllOff: async () => {}, refreshControl: async () => {} };
  const app = { dom: createDom(), pipeline: ps, api: { describeNodes: async () => ({ nodes }) } };
  const fields = partFields(app), finder = moduleRows(app, () => {}, Object.assign(() => null, { fields: fields.list }));
  await fields.load();
  assert.deepEqual(finder.find("weights").map((h) => h.id), ["@model|weights"]);
  assert.deepEqual(finder.find("lora strength").map((h) => h.id), ["@module.lora|strength_1"], "the first LoRA stands for all of them");
  assert.deepEqual(finder.find("lora").map((h) => h.id), ["lora"], "the part's name alone finds the part");
  const page = models(app)();
  document.body.append(page.node);
  await new Promise((r) => setTimeout(r, 5));
  page.reveal("@module.lora|strength_1");
  await new Promise((r) => setTimeout(r, 120));
  const row = document.body.querySelector('[data-setting="module.lora.strength_1"]');
  assert.ok(row && row.classList.contains("cx-found") && row.closest("details").open, "its group is open and the row is marked");
  page.node.remove(); document.body.replaceChildren();
});

test("the Prompt enhancer's switch is the one of its own step, and a row keeps its place when its module is switched", async () => {
  const saved = [], slots = [{ id: "module.prompt_enhancer", module: "prompt_enhancer", node: "FunUIEnhancePrompt", inputs: { enabled: true } }];
  const mods = { conditioning_prompt_enhancer: { id: "conditioning_prompt_enhancer", title: "Prompt enhancer", category: "conditioning", nodes: ["FunUIEnhancePrompt"], settings: {} },
    alpha: { id: "alpha", title: "Alpha", category: "conditioning", settings: { enabled: { type: "bool", default: false } } } };
  const ps = { slots: () => slots, snapshot: () => ({ slots }), ensureLoaded: async () => {}, subscribe: () => () => {}, restore: async () => ({ refused: [] }),
    loading: () => false, loadError: () => null, saveNotes: () => [], incomplete: () => [], refused: () => [], queueable: () => true, removedIds: () => [], offered: () => [],
    save: async (x) => { saved.push(x); Object.entries(x.inputs).forEach(([id, v]) => Object.assign(slots.find((s) => s.id === id).inputs, v)); },
    modulesById: () => mods, control: () => ({ conditioning_prompt_enhancer: { controllable: true }, alpha: { controllable: true } }), usefulness: () => () => true,
    isOff: () => false, allOff: () => false, currentValues: () => ({}), setOff: async () => assert.fail("it has a switch of its own"), setAllOff: async () => {}, refreshControl: async () => {} };
  const app = { dom: createDom(), pipeline: ps, api: { describeNodes: async () => ({ nodes: { FunUIEnhancePrompt: { title: "Prompt enhancer", widgets: [{ name: "enabled", type: "BOOLEAN", default: false }] } } }) } };
  const page = models(app)();
  document.body.append(page.node);
  await new Promise((r) => setTimeout(r, 10));
  const click = (text) => [...document.body.querySelectorAll(".cx-link")].reverse().find((r) => r.textContent.startsWith(text)).click();
  const names = () => [...document.body.querySelectorAll(".cx-link")].map((r) => r.textContent).filter((t) => /^(Prompt enhancer|Alpha)/.test(t));
  click("Conditioning");
  await new Promise((r) => setTimeout(r, 5));
  assert.deepEqual(names(), ["Prompt enhancerOn", "AlphaOff"]);
  click("Prompt enhancer");
  await new Promise((r) => setTimeout(r, 5));
  document.body.querySelector('[data-setting="conditioning_prompt_enhancer.enabled"] input').click();
  await new Promise((r) => setTimeout(r, 20));
  assert.deepEqual(saved, [{ inputs: { "module.prompt_enhancer": { enabled: false } } }]);
  assert.deepEqual(names(), ["Prompt enhancerOff", "AlphaOff"], "still above Alpha while the list is open");
  page.node.remove(); document.body.replaceChildren();
});

test("search matches the start of a word in a name, not any letters inside a hint", async () => {
  const { moduleRows } = await import("./modulelist.js");
  const mods = { two_stage: { id: "two_stage", title: "Two stages", category: "sampling", settings: { s: { label: "Draw small", type: "bool", default: false, hint: "Draws small first to speed up the run." } } },
    markup: { id: "markup", title: "Prompt markup", category: "post", settings: {} } };
  const ps = { modulesById: () => mods, control: () => ({ two_stage: { controllable: true }, markup: { controllable: true } }), usefulness: () => () => true,
    isOff: () => false, allOff: () => false, currentValues: () => ({}) };
  const finder = moduleRows({ dom: createDom(), pipeline: ps, api: {} }, () => {});
  assert.deepEqual(finder.find("up").map((h) => h.label), [], "'speed up' inside a hint does not count");
});

test("a model step with no file found is still listed, and says which folder to put the file in", async () => {
  const { needsChoice } = await import("./models.js");
  const slot = { id: "model", node: "FunUIModel", inputs: { denoiser: "" } };
  const spec = { widgets: [{ name: "denoiser", type: "COMBO", choices: [] }] };
  assert.equal(needsChoice(slot, spec, false), true);
});

test("a module that has a switch of its own reads On or Off by that switch, not “nothing picked”", async () => {
  for (const [enabled, word] of [[true, /On$/], [false, /Off$/]]) {
    const slots = [{ id: "m", node: "FunUIDiffusionModelLoader", group: "Loaders", inputs: { model_name: "h3.safetensors" } },
      { id: "compile", node: "FunUICompile", group: "Loaders", station: true, module: "compile_model", inputs: { enabled } }];
    const mod = { id: "compile_model", title: "Compile the model", category: "model", settings: { enabled: {} } };
    const ps = { slots: () => slots, snapshot: () => ({ slots }), ensureLoaded: async () => {}, subscribe: () => () => {}, restore: async () => ({ refused: [] }),
      loading: () => false, loadError: () => null, saveNotes: () => [], incomplete: () => [], refused: () => [], queueable: () => true, removedIds: () => [], offered: () => [],
      modulesById: () => ({ compile_model: mod }), control: () => ({ compile_model: { controllable: true } }), usefulness: () => () => true, isOff: () => false, allOff: () => false,
      currentValues: () => ({ compile_model: { enabled } }), setOff: async () => {}, setAllOff: async () => {}, refreshControl: async () => {} };
    const nodes = { FunUIDiffusionModelLoader: { widgets: [{ name: "model_name", type: "COMBO", choices: ["h3.safetensors"] }] },
      FunUICompile: { widgets: [{ name: "enabled", type: "BOOLEAN", default: false }] } };
    const page = models({ dom: createDom(), pipeline: ps, api: { describeNodes: async () => ({ nodes }) } })();
    document.body.append(page.node);
    await new Promise((r) => setTimeout(r, 5));
    const row = [...document.body.querySelectorAll(".cx-link")].find((b) => /Compile the model/.test(b.textContent));
    assert.ok(row, "the module has its row");
    assert.match(document.body.textContent, /Model/);
    assert.doesNotMatch(row.textContent, /nothing picked/);
    assert.match(row.textContent, word);
    document.body.replaceChildren();
  }
});

test("a failed read of the backend's files is asked again, and the steps are not called not installed", async () => {
  const slots = [{ id: "m", node: "FunUIDiffusionModelLoader", group: "Loaders", inputs: { model_name: "h3.safetensors" } }];
  let notify = () => {}, calls = 0;
  const ps = { slots: () => slots, snapshot: () => ({ slots }), ensureLoaded: async () => {}, subscribe: (fn) => { notify = fn; return () => {}; }, restore: async () => ({ refused: [] }),
    loading: () => false, loadError: () => null, saveNotes: () => [], incomplete: () => [], refused: () => [], queueable: () => true, removedIds: () => [], offered: () => [] };
  const nodes = { FunUIDiffusionModelLoader: { widgets: [{ name: "model_name", type: "COMBO", choices: ["h3.safetensors"] }] } };
  const api = { describeNodes: async () => { if (calls++ === 0) throw new Error("backend down"); return { nodes }; }, packProviders: async () => ({}) };
  const page = models({ dom: createDom(), pipeline: ps, api })();
  document.body.append(page.node);
  await new Promise((r) => setTimeout(r, 0));
  notify();
  await new Promise((r) => setTimeout(r, 0));
  assert.equal(calls, 2, "asked again after the failure");
  assert.doesNotMatch(document.body.textContent, /Not installed/);
  page.node.remove(); document.body.replaceChildren();
});

test("a backend that comes back is asked again, and a good answer clears the old error", async () => {
  let failing = true, loaded = 0;
  const slots = [{ id: "m", node: "FunUIDiffusionModelLoader", group: "Loaders", inputs: { model_name: "h3.safetensors" } }];
  const ps = { slots: () => slots, snapshot: () => ({ slots }), ensureLoaded: async () => { loaded++; }, subscribe: () => () => {}, restore: async () => ({ refused: [] }),
    loading: () => false, loadError: () => null, saveNotes: () => [], incomplete: () => [], refused: () => [], queueable: () => true, removedIds: () => [], offered: () => [] };
  const nodes = { FunUIDiffusionModelLoader: { widgets: [{ name: "model_name", type: "COMBO", choices: ["h3.safetensors"] }] } };
  const api = { describeNodes: async () => { if (failing) throw new Error("backend down"); return { nodes }; }, packProviders: async () => ({}) };
  let hear;
  const page = models({ dom: createDom(), pipeline: ps, api, on: (fn) => { hear = fn; return () => {}; } })();
  document.body.append(page.node);
  await new Promise((r) => setTimeout(r, 0));
  assert.match(document.body.textContent, /backend down/);
  failing = false;
  hear("backend");
  await new Promise((r) => setTimeout(r, 20));
  assert.ok(loaded >= 1);
  assert.doesNotMatch(document.body.textContent, /backend down/);
  page.node.remove(); document.body.replaceChildren();
});

test("a module has one switch: it says whether the module runs, wherever the project keeps it", async () => {
  const values = { a: { enabled: true }, _off: {} }, calls = [], slot = { id: "module.sla", node: "FunUI SLA", module: "sla", station: true, inputs: { enabled: false } }, off = new Set(["a"]);
  const mods = { a: { id: "a", title: "Sharpness", category: "sampling", settings: { enabled: { type: "bool", default: false, label: "Restore fine detail", hint: "Wins back detail." } } },
    sla: { id: "sla", title: "SLA attention", category: "sampling", settings: {}, blocked: "Needs an NVIDIA card, and this backend has none." } };
  const ps = { slots: () => [slot], snapshot: () => ({ slots: [slot] }), ensureLoaded: async () => {}, subscribe: () => () => {}, restore: async () => ({ refused: [] }),
    loading: () => false, loadError: () => null, saveNotes: () => [], incomplete: () => ["Sharpness: Blocks names no block of the model."], refused: () => [], queueable: () => false, removedIds: () => [], offered: () => [],
    modulesById: () => mods, control: () => ({ a: { controllable: true }, sla: { controllable: true } }), usefulness: () => () => true, isOff: (id) => off.has(id), allOff: () => false, currentValues: () => values,
    save: async (b) => { Object.assign(slot.inputs, b.inputs["module.sla"]); }, setModuleValue: async (id, k, v) => { calls.push([id, k, v]); values[id][k] = v; },
    setOff: async (id, on) => { calls.push(["off", id, on]); on ? off.add(id) : off.delete(id); }, setAllOff: async () => {}, refreshControl: async () => {} };
  const nodes = { "FunUI SLA": { title: "SLA", widgets: [{ name: "enabled", type: "BOOLEAN", label: "Use SLA", default: false }, { name: "topk", type: "INT", label: "Keep share" }] } };
  const page = models({ dom: createDom(), pipeline: ps, api: { describeNodes: async () => ({ nodes }) } })();
  document.body.append(page.node);
  await new Promise((r) => setTimeout(r, 5));
  await openKind("Sampling");
  const row = (name) => [...document.body.querySelectorAll(".cx-link")].filter((r) => r.textContent.startsWith(name)).pop();
  const switches = () => [...[...document.body.querySelectorAll(".cx-modal")].pop().querySelectorAll("input[role=switch]")];
  assert.match(row("Sharpness").textContent, /Off$/, "left out by an older project, though its own switch is on");
  assert.match(row("SLA").textContent, /Not available$/);
  row("SLA").click(); await new Promise((r) => setTimeout(r, 5));
  assert.equal(switches().length, 1); assert.equal(switches()[0].disabled, true);
  assert.match([...document.body.querySelectorAll(".cx-modal")].pop().textContent, /Needs an NVIDIA card/);
  slot.inputs.enabled = true;
  row("Sharpness").click(); await new Promise((r) => setTimeout(r, 5));
  assert.equal(switches().length, 1); assert.equal(switches()[0].checked, false);
  switches()[0].click(); await new Promise((r) => setTimeout(r, 10));
  assert.deepEqual(calls, [["off", "a", false], ["a", "enabled", true]]);
  assert.match([...document.body.querySelectorAll(".cx-modal")].pop().textContent, /names no block/, "what stops the run is said where it is set");
  assert.equal(row("Sharpness").dataset.tone || row("Sharpness").className.match(/danger/)?.[0], "danger");
  page.node.remove(); document.body.replaceChildren();
});

test("the banner sends nobody after a red mark that is not there, and names no part by its internal name", async () => {
  const mods = { streaming: { id: "streaming", title: "Streaming", category: "sampling", settings: {} }, lora: { id: "lora", title: "LoRA", category: "sampling", settings: {} } };
  const slot = { id: "module.lora", node: "FunUI lora", module: "lora", inputs: {} };
  let says = ["Streaming's Continue motion does not work with Growing picture."];
  const ps = { slots: () => [slot], snapshot: () => ({ slots: [slot] }), ensureLoaded: async () => {}, subscribe: () => () => {}, loading: () => false, loadError: () => null, saveNotes: () => [], incomplete: () => says, refused: () => [], queueable: () => false,
    modulesById: () => mods, control: () => ({ streaming: { controllable: true }, lora: { controllable: true } }), usefulness: () => () => true, isOff: () => false, allOff: () => false, currentValues: () => ({}) };
  let answer;
  const open = async () => {
    document.body.replaceChildren();
    const page = models({ dom: createDom(), pipeline: ps, api: { describeNodes: () => new Promise((r) => { answer = () => r({ nodes: { "FunUI lora": { title: "LoRA", widgets: [{ name: "merge", type: "BOOLEAN" }] } } }); }) } })();
    document.body.append(page.node);
    await new Promise((r) => setTimeout(r, 5));
    assert.equal(page.node.querySelectorAll(".cx-link").length, 0, "nothing is listed before the parts are known");
    assert.match(page.node.textContent, /Loading/);
    answer();
    await new Promise((r) => setTimeout(r, 5));
    return page.node.textContent;
  };
  assert.match(await open(), /open what is marked in red/);
  const red = () => [...document.querySelectorAll(".cx-link")].filter((r) => /danger/.test(r.className + r.dataset.tone));
  assert.ok(red().length, "the clash marks its module");
  says = ["No backend is connected."];
  const text = await open();
  assert.match(text, /Not ready to generate yet\. No backend is connected\./);
  assert.doesNotMatch(text, /marked in red/);
  says = ["module.lora: LoRA: style.safetensors is not among the backend's files."];
  await open();
  await openKind("Sampling"); await openKind("LoRA");
  assert.doesNotMatch(document.body.textContent, /module\./);
  assert.equal(document.body.textContent.split("is not among the backend's files").length, 2, "said once");
});

test("another model brings its own forms and files, and the seed box shows only when it is used", async () => {
  const slot = { id: "model", node: "FunUI Model", inputs: { family: "h3", denoiser: "" } }, steps = { id: "sampling", node: "FunUI Sampling", inputs: { seed: 5, steps: 20 }, roles: [{ at: "generation.seed", input: "seed" }] };
  const asked = [], prefs = { random_seed: true };
  const ps = { slots: () => [slot, steps], snapshot: () => ({ slots: [] }), ensureLoaded: async () => {}, subscribe: () => () => {}, restore: async () => ({ refused: [] }),
    loading: () => false, loadError: () => null, saveNotes: () => [], incomplete: () => [], refused: () => [], queueable: () => true, removedIds: () => [], offered: () => [], activeModules: () => [], currentValues: () => ({}),
    save: async (b) => { for (const [id, v] of Object.entries(b.inputs)) Object.assign(id === "model" ? slot.inputs : steps.inputs, v);
      if (slot.inputs.family === "sd15") steps.roles = [...steps.roles.slice(0, 1), { at: "project.video", input: "length", drives: "frames", grid: [8, 1] }]; } };          // the new model's own roles come back with the save
  const api = { describeNodes: async (classes, fresh, family) => { asked.push(family); return { nodes: { "FunUI Model": { title: "Model", widgets: [{ name: "family", type: "COMBO", choices: ["h3", "sd15"] }, { name: "denoiser", type: "COMBO", choices: [`${family}.safetensors`] }] },
    "FunUI Sampling": { title: "Steps and sampler", widgets: [{ name: "seed", type: "INT" }, { name: "steps", type: "INT" }] } } }; } };
  const open = { num_frames_per_scene: 124 };
  const page = models({ dom: createDom(), pipeline: ps, api, project: { project: open, video: {}, setField: (k, v) => { open[k] = v; }, pref: (k, d) => prefs[k] ?? d, setPref: (k, v) => { prefs[k] = v; } } })();
  document.body.append(page.node);
  await new Promise((r) => setTimeout(r, 5));
  const win = () => [...document.body.querySelectorAll(".cx-modal")].pop();
  const row = (name) => [...page.node.querySelectorAll(".cx-link")].find((r) => r.textContent.startsWith(name));
  row("Model").click();
  const family = win().querySelector("select");
  family.value = "sd15"; family.dispatchEvent(new window.Event("change", { bubbles: true }));
  await new Promise((r) => setTimeout(r, 10));
  assert.deepEqual(asked, ["h3", "sd15"]);
  assert.equal(open.num_frames_per_scene, 121, "the project's length moves to a count the new model makes");
  assert.match(win().textContent, /sd15\.safetensors/);
  row("Steps and sampler").click();
  assert.ok(!win().querySelector('input[aria-label="seed"]'), "a random seed each time: no box that is not used");
  win().querySelector("input[role=switch]").click();
  await new Promise((r) => setTimeout(r, 5));
  assert.ok(win().querySelector('input[aria-label="seed"]'));
  page.node.remove(); document.body.replaceChildren();
});
