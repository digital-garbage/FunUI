import test from "node:test";
import assert from "node:assert/strict";
import { setupDom, teardownDom } from "../../composer/tests/_dom.js";
import { _resetNotices } from "../../composer/elements/notice.js";
import { createDom } from "../../shell/dom.js";
import { addTags, bulk, frequency, joinTags, splitTags } from "./captions.js";

let feature;
test.before(async () => { setupDom(); feature = (await import("./index.js")).default; });
test.after(() => { _resetNotices(); teardownDom(); });

const wait = (ms = 20) => new Promise((r) => setTimeout(r, ms));

function fake({ enabled = true } = {}) {
  const calls = [];
  const doc = { name: "cats", trigger: "", settings: {}, items: [
    { id: "aaaaaaaaaaaa", src: { kind: "bin", id: "bbbbbbbbbbbb" }, media_kind: "image", label: "own", caption: "cat, grey", name: "a.png" },
    { id: "cccccccccccc", src: { kind: "output", type: "output", subfolder: "", filename: "v.mp4" }, media_kind: "video", label: "liked", caption: "", name: "v.mp4" },
  ] };
  const run = { run: "", state: "idle", loss: [], loss_from: 0, step: 0, total: 0 };
  const api = {
    trainState: async () => ({ enabled }),
    trainSets: async () => ({ sets: [{ name: "cats", count: 2 }] }),
    trainSet: async () => structuredClone(doc),
    trainSaveSet: async (name, d) => { calls.push(["save", name, d]); return d; },
    trainClips: async () => ({ clips: { "output:/v.mp4": { frames: 124, fps: 24 } } }),
    trainAdd: async () => ({ set: doc, added: 0 }),
    trainRated: async () => ({ results: [], counts: { liked: 3 } }),
    trainTaggers: async () => ({ taggers: [{ id: "wd_vit_v3", title: "WD ViT v3", state: "absent", hint: "", done: 0, total: 0 }] }),
    trainAutotagState: async () => ({ state: "idle" }),
    trainRun: async () => ({ ...run }),
    trainRuns: async () => [],
    trainPlan: async (set, slots, settings) => { calls.push(["plan", set, settings]); return { request: { set: "x" }, problems: [] }; },
    trainStart: async (g) => { calls.push(["queue", g]); return "pid"; },
    trainStop: async () => { calls.push(["stop"]); return { stopped: true }; },
    media: async () => ({ media: [{ id: "bbbbbbbbbbbb", name: "a.png", kind: "image" }, { id: "dddddddddddd", name: "s.wav", kind: "audio" }] }),
    uploadMedia: async () => ({ media: [], problems: [] }),
  };
  const app = { api, dom: createDom(), pipeline: { slots: () => [{ id: "model" }] }, say: () => {}, on: () => () => {} };
  return { api, app, calls, doc, run };
}

const open = async (f) => {
  const host = document.createElement("div");
  document.body.append(host);
  const off = feature.setup({ host, app: f.app });
  await wait();
  const button = [...host.querySelectorAll("button")].find((b) => b.textContent.includes("Training"));
  return { host, button, off };
};
const text = () => document.body.textContent;
const tab = (label) => click(label === "Results" ? "See results" : label === "Train" ? "Back to training" : label);
const click = (label, root = document) => [...root.querySelectorAll("button")].find((b) => b.textContent.trim() === label);

test("captions: tags are trimmed and unique, counts are per caption, bulk edits only the chosen", () => {
  assert.deepEqual(splitTags(" a,B ,, a\nc "), ["a", "B", "c"]);
  assert.equal(joinTags(["x", "X", " y "]), "x, y");
  assert.deepEqual(frequency([{ caption: "a, b" }, { caption: "a, a" }, { caption: "c" }]).map((x) => [x.tag, x.count]), [["a", 2], ["b", 1], ["c", 1]]);
  const items = [{ id: "x", caption: "cat, dog" }, { id: "y", caption: "cat" }];
  assert.equal(bulk(items, "remove", "cat", "", new Set(["x"])), 1);
  assert.deepEqual(items.map((i) => i.caption), ["dog", "cat"]);
  assert.equal(bulk(items, "replace", "cat", "lion"), 1);
  assert.equal(bulk(items, "prepend", "zq"), 2);
  assert.equal(items[1].caption, "zq, lion");
  assert.equal(bulk(items, "add", ""), 0);
  const prose = [{ id: "p", caption: "A fox runs.\nIt jumps, twice,  home" }];
  assert.equal(bulk(prose, "add", "sky"), 1);
  assert.equal(prose[0].caption, "A fox runs.\nIt jumps, twice, home, sky", "only commas are touched: the words stay as written");
  assert.equal(addTags("a fox, running home.", ["A  Fox", "grass", "sky"]), "a fox, running home., grass, sky");
  assert.equal(addTags("", ["x", "y"]), "x, y");
  assert.equal(addTags("a long prompt,", ["x"]), "a long prompt, x");
});

test("a step opens at its top, also when the one before was scrolled down", async () => {
  const f = fake(), { button, off } = await open(f);
  button.click();
  await wait(40);
  const body = document.querySelector(".cx-modal-body");
  body.style.overflowY = "auto"; body.scrollTop = 300;
  click("See results").click();
  assert.equal(body.scrollTop, 0);
  off();
});

test("the window is hidden while the add-on is off", async () => {
  const f = fake({ enabled: false });
  const { button, off } = await open(f);
  assert.ok(button.hidden);
  off();
});

test("the Data step lists the sets, offers the three sources and can be skipped", async () => {
  const f = fake();
  const { button, off } = await open(f);
  assert.ok(!button.hidden);
  button.click();
  await wait(60);
  const t = text();
  for (const word of ["Drop pictures or clips here", "Choose in your Bin", "Liked results", "Bad composition results", "Bad image results", "Skip to training", "Next: tags"]) assert.ok(t.includes(word), word);
  assert.ok(t.includes("2 in \"cats\""), "the open set is summarised");
  assert.ok(document.querySelectorAll(".cx-cell").length === 1, "only pictures and clips are offered from the Bin, not sound");
  off();
});

test("Tags step: a text box per item under its picture; typing saves the set and keeps the text as typed", async () => {
  const f = fake();
  const { button, off } = await open(f);
  button.click();
  await wait(60);
  click("Next: tags").click();
  await wait(20);
  assert.equal(document.querySelectorAll(".cx-captioned").length, 2);
  const box = document.querySelector(".cx-captioned textarea");
  assert.equal(box.value, "cat, grey");
  box.value = "A cat\nsits, calmly";
  box.dispatchEvent(new window.Event("input", { bubbles: true }));
  await wait(700);
  const saved = f.calls.filter((c) => c[0] === "save").pop();
  assert.equal(saved[2].items[0].caption, "A cat\nsits, calmly");
  assert.ok(box.isConnected && document.querySelector(".cx-captioned textarea") === box, "saving does not redraw the step: the box being typed in stays");
  off();
});

test("Train step: Start sends the settings and the pipeline to the plan and queues the graph", async () => {
  const f = fake();
  const { button, off } = await open(f);
  button.click();
  await wait(60);
  click("Skip to training").click();
  await wait(20);
  assert.ok(text().includes("Start training"));
  click("Start training").click();
  await wait(40);
  const plan = f.calls.find((c) => c[0] === "plan");
  assert.equal(plan[1], "cats");
  assert.equal(plan[2].steps, 500);
  assert.ok(f.calls.some((c) => c[0] === "queue"));
  off();
});

test("Train step: More settings stays open while an option in it is changed", async () => {
  const f = fake();
  const { button, off } = await open(f);
  button.click();
  await wait(60);
  click("Skip to training").click();
  await wait(20);
  const more = () => document.querySelector("details.cx-collapsible");
  more().open = true;
  more().dispatchEvent(new Event("toggle"));
  const select = [...more().querySelectorAll("select")][0];
  select.value = "LoHa";
  select.dispatchEvent(new Event("change", { bubbles: true }));
  await wait(40);
  assert.equal(more().open, true);
  off();
});

test("Tags step: the prefix and postfix are the set's own, saved with it and sent to the run", async () => {
  const f = fake();
  const { button, off } = await open(f);
  button.click();
  await wait(60);
  click("Next: tags").click();
  await wait(20);
  const field = (label) => [...document.querySelectorAll(".cx-field")].find((x) => x.textContent.startsWith(label)).querySelector("input");
  for (const [label, text] of [["Prefix", "zq " + "a long prefix of many words, ".repeat(12) + "[Shot 1]"], ["Postfix", "end"]]) {
    const input = field(label);
    input.value = text;
    input.dispatchEvent(new window.Event("change", { bubbles: true }));
  }
  await wait(700);
  const saved = f.calls.filter((c) => c[0] === "save").pop();
  assert.equal(saved[2].trigger, "zq " + "a long prefix of many words, ".repeat(12) + "[Shot 1]", "a long prefix is kept whole");
  assert.equal(saved[2].postfix, "end");
  click("Next: train").click();
  await wait(20);
  click("Start training").click();
  await wait(40);
  const plan = f.calls.find((c) => c[0] === "plan");
  assert.equal(plan[2].trigger.slice(0, 2), "zq");
  assert.ok(plan[2].trigger.endsWith("[Shot 1]"));
  assert.equal(plan[2].postfix, "end");
  off();
});

test("items left out of a run are named", async () => {
  const f = fake();
  f.api.trainPlan = async () => ({ request: { set: "x", left_out: ["a.png is no longer there", "b.png is no longer there", "c.png is no longer there", "d.png is no longer there"] }, problems: [] });
  const { button, off } = await open(f);
  button.click();
  await wait(60);
  click("Skip to training").click();
  await wait(20);
  click("Start training").click();
  await wait(40);
  assert.ok(document.body.textContent.includes("Left out of the training: a.png is no longer there"));
  assert.ok(document.body.textContent.includes("and 1 more"));
  off();
});

test("a refused plan shows the reason and starts nothing", async () => {
  const f = fake();
  f.api.trainPlan = async () => ({ request: {}, problems: ["the pipeline has no clip loader"] });
  const { button, off } = await open(f);
  button.click();
  await wait(60);
  click("Skip to training").click();
  await wait(20);
  click("Start training").click();
  await wait(40);
  assert.ok(text().includes("no clip loader"));
  assert.ok(!f.calls.some((c) => c[0] === "queue"));
  off();
});

test("a run in progress draws its loss, then reports the saved file; Stop asks the server", async () => {
  const f = fake();
  let n = 0;
  f.api.trainRun = async (since) => {
    n += 1;
    if (n < 3) return { run: "", state: "idle", loss: [], loss_from: 0 };
    if (n === 3) return { run: "r1", state: "training", step: 2, total: 5, elapsed: 4, message: "", loss: [0.9, 0.7], loss_from: since };
    return { run: "r1", state: "done", step: 5, total: 5, elapsed: 9, message: "", loss: [0.5, 0.4, 0.3].slice(0, 5 - since), loss_from: since, lora: "cats_lora.safetensors" };
  };
  const { button, off } = await open(f);
  button.click();
  await wait(60);
  click("Skip to training").click();
  await wait(20);
  click("Start training").click();
  await wait(1200);
  assert.ok(text().includes("Graphs and previews are on the Results step"), "Train only says where to look");
  assert.ok(!document.querySelector(".cx-chart"), "the graph is not on the Train tab");
  tab("Results").click();
  await wait(20);
  assert.ok(text().includes("Step 2 of 5"), "progress is shown");
  assert.ok(document.querySelector(".cx-chart path.cx-chart-line"), "the loss is drawn");
  tab("Train").click();
  await wait(20);
  click("Stop").click();
  await wait(30);
  const ask = [...document.querySelectorAll(".cx-modal")].pop();
  assert.match(ask.textContent, /at step 2 of \d for good\? It cannot be carried on/);
  assert.ok(!f.calls.some((c) => c[0] === "stop"), "asked first");
  [...ask.querySelectorAll("button")].find((x) => x.textContent === "Stop").click();
  await wait(40);
  assert.ok(f.calls.some((c) => c[0] === "stop"));
  tab("Results").click();
  await wait(1200);
  assert.ok(text().includes("cats_lora.safetensors"));
  off();
});

test("rated results are added with the captions the server built, and changing what to include asks again", async () => {
  const f = fake();
  const asked = [];
  f.api.trainRated = async (include) => { asked.push(include); return { results: [{ label: "liked", media: { type: "output", subfolder: "", filename: "x.mp4" }, caption: include.includes("postfix") ? "a red fox 35mm" : "a red fox" }], counts: { liked: 1 } }; };
  const added = [];
  f.api.trainAdd = async (name, entries) => { added.push(entries); return { set: f.doc, added: entries.length }; };
  const { button, off } = await open(f);
  button.click();
  await wait(60);
  assert.deepEqual(asked[0], ["main"], "the main prompt alone is the default");
  click("Add these results").click();
  await wait(40);
  assert.equal(added[0][0].caption, "a red fox");
  assert.equal(added[0][0].media_kind, "video");
  const box = [...document.querySelectorAll(".cx-checklist .cx-check-row")].find((r) => r.textContent.includes("Postfix")).querySelector("input");
  box.click();
  await wait(40);
  assert.deepEqual(asked[asked.length - 1].sort(), ["main", "postfix"]);
  click("Add these results").click();
  await wait(40);
  assert.equal(added[1][0].caption, "a red fox 35mm");
  off();
});

test("Tags step: Remove selected takes the ticked items out of the set and saves", async () => {
  const f = fake();
  const { button, off } = await open(f);
  button.click();
  await wait(60);
  click("Next: tags").click();
  await wait(20);
  document.querySelector(".cx-captioned-pick").click();
  click("Remove selected").click();
  await wait(40);
  const yes = [...document.querySelectorAll("button")].filter((b) => b.textContent.trim() === "Remove").pop();
  yes.click();
  await wait(700);
  const saved = f.calls.filter((c) => c[0] === "save").pop();
  assert.equal(saved[2].items.length, 1);
  assert.equal(saved[2].items[0].id, "cccccccccccc");
  off();
});

test("Tags step: what is typed for the bulk edit stays while a tagger is being downloaded", async () => {
  const f = fake();
  f.api.trainTaggers = async () => ({ taggers: [{ id: "wd_vit_v3", title: "WD ViT v3", state: "downloading", hint: "", done: 1, total: 9 }] });
  const { button, off } = await open(f);
  button.click();
  await wait(60);
  click("Next: tags").click();
  await wait(20);
  const box = (name) => document.querySelector(`input[aria-label="${name}"]`), was = box("Tag");
  for (const [name, word] of [["Tag", "cat"], ["Replace with", "lion"]]) { box(name).value = word; box(name).dispatchEvent(new window.Event("input", { bubbles: true })); }
  for (let i = 0; i < 40 && box("Tag") === was; i += 1) await wait(100);
  assert.notEqual(box("Tag"), was, "drawn again");
  assert.deepEqual([box("Tag").value, box("Replace with").value], ["cat", "lion"]);
  off();
});

test("rated results are shown as pictures, and only the picked ones are added", async () => {
  const f = fake();
  f.api.trainRated = async () => ({ results: [
    { label: "liked", media: { type: "output", subfolder: "", filename: "x.mp4" }, caption: "a" },
    { label: "liked", media: { type: "output", subfolder: "", filename: "y.png" }, caption: "b" }], counts: { liked: 2 } });
  const added = [];
  f.api.trainAdd = async (name, entries) => { added.push(entries); return { set: f.doc, added: entries.length }; };
  const { button, off } = await open(f);
  button.click();
  await wait(60);
  assert.ok(text().includes("2 rated results found"));
  const cells = [...document.querySelectorAll(".cx-cell")];
  assert.equal(cells.length, 3, "one bin item and the two rated results are drawn as pictures");
  (cells[2].querySelector("button") || cells[2]).click();
  await wait(20);
  assert.ok(text().includes("1 picked: only those are added"));
  click("Add these results").click();
  await wait(40);
  assert.equal(added[0].length, 1);
  assert.equal(added[0][0].src.filename, "y.png");
  off();
});

test("Tags step: a clip's frame count and rate show beside its label", async () => {
  const f = fake();
  const { button, off } = await open(f);
  button.click();
  await wait(60);
  click("Next: tags").click();
  await wait(100);
  assert.ok(text().includes("124 f · 24 fps"));
  off();
});

test("a preview step pauses the run, the pipeline makes a preview with the LoRA so far, and training carries on", async () => {
  const f = fake();
  f.doc.settings = { preview_strength: -0.8 };
  const previews = [];
  f.app.runner = { preview: async (o) => { previews.push(o); return { image: { filename: "pv.mp4", subfolder: "", type: "output" } }; } };
  let queued = 0, polls = 0;
  f.api.trainStart = async (g) => { queued += 1; f.calls.push(["queue", g]); return "pid"; };
  f.api.trainRun = async () => {
    polls += 1;
    if (queued === 0) return { run: "", state: "idle", loss: [], loss_from: 0 };
    if (queued === 1) return polls % 2 ? { run: "r1", state: "training", step: 2, total: 6, elapsed: 3, message: "", loss: [0.9, 0.8], loss_from: 0 }
      : { run: "r1", state: "paused", step: 2, total: 6, elapsed: 3, message: "", loss: [], loss_from: 2, paused: { reason: "preview", step: 2, preview: "cats_preview.safetensors", checkpoint: true } };
    if (polls % 3 === 0) return { run: "r1", state: "paused", step: 2, total: 6, message: "", loss: [], loss_from: 2, paused: { reason: "preview", step: 2, preview: "cats_preview.safetensors", checkpoint: true } };   // the record still shows the pause until the new run begins
    return { run: "r1", state: "done", step: 6, total: 6, elapsed: 9, message: "", loss: [0.7, 0.6, 0.5, 0.4], loss_from: 2, lora: "cats_lora.safetensors" };
  };
  const { button, off } = await open(f);
  button.click();
  await wait(60);
  click("Skip to training").click();
  await wait(20);
  click("Start training").click();
  tab("Results").click();
  await wait(3600);
  assert.equal(previews.length, 1);
  assert.equal(previews[0].lora, "cats_preview.safetensors");
  assert.equal(previews[0].strength, -0.8, "the preview uses the strength set for it, here a negative one");
  assert.ok(!("preview_strength" in f.calls.find((c) => c[0] === "plan")[2]), "and it is not sent to the trainer");
  assert.equal(queued, 2, "training was queued again to carry on");
  const plans = f.calls.filter((c) => c[0] === "plan");
  assert.equal(plans[1][2].resume, "r1");
  assert.ok(text().includes("Step 2"), "the preview is shown with its step");
  await wait(3000);
  assert.ok(text().includes("cats_lora.safetensors"));
  off();
});

test("a preview asked while the backend is still closing the training run is retried, not skipped", async () => {
  const f = fake();
  let asks = 0;
  f.app.runner = { preview: async () => { asks += 1; return asks < 3 ? { busy: true, error: "A run is already going: the preview waits for it." } : { image: { filename: "pv.png", subfolder: "", type: "output" } }; } };
  let queued = 0;
  f.api.trainStart = async () => { queued += 1; return "pid"; };
  const pause = { reason: "preview", step: 150, preview: "p.safetensors", checkpoint: true };
  f.api.trainRun = async () => (queued === 0 ? { run: "", state: "idle", loss: [], loss_from: 0 } : queued === 1 ? { run: "r1", started: 1, state: "paused", step: 150, total: 600, loss: [], loss_from: 0, paused: pause }
    : { run: "r1", started: 2, state: "training", step: 160, total: 600, loss: [], loss_from: 0 });
  const { button, off } = await open(f);
  button.click();
  await wait(60);
  click("Skip to training").click();
  await wait(20);
  click("Start training").click();
  tab("Results").click();
  await wait(5500);
  assert.equal(asks, 3, "asked again until the run was closed");
  assert.equal(queued, 2, "training carried on afterwards");
  assert.ok(text().includes("Step 150"), "the preview is kept with its own step");
  off();
});

test("a pause that the window never saw training towards is still shown at the step the server is at", async () => {
  const f = fake();
  f.app.runner = { preview: async () => ({ image: { filename: "pv.png", subfolder: "", type: "output" } }) };
  let queued = 0;
  f.api.trainStart = async () => { queued += 1; return "pid"; };
  const pause = (step, started) => ({ run: "r1", state: "paused", step, total: 6, started, elapsed: 3, message: "", loss: [0.9, 0.8], loss_from: 0, paused: { reason: "user", step, preview: "p.safetensors", checkpoint: true } });
  f.api.trainRun = async () => (queued === 0 ? { run: "", state: "idle", loss: [], loss_from: 0 } : queued === 1 ? pause(2, 100) : pause(4, 200));
  const { button, off } = await open(f);
  button.click();
  await wait(60);
  click("Skip to training").click();
  await wait(20);
  click("Start training").click();
  await wait(1100);
  assert.ok(text().includes("paused at step 2"));
  click("Resume").click();
  await wait(1400);
  assert.ok(text().includes("paused at step 4"), "the second pause is not mistaken for the old one");
  off();
});

test("Pause asks the server, a paused run offers Resume, Preview now and Stop, and Stop ends it", async () => {
  const f = fake();
  f.app.runner = { preview: async () => ({ error: "x" }) };
  let phase = 0;
  f.api.trainPause = async () => { f.calls.push(["pause"]); phase = 2; return { paused: true }; };
  f.api.trainStart = async () => { phase = 1; return "pid"; };
  f.api.trainRun = async () => phase === 0 ? { run: "", state: "idle", loss: [], loss_from: 0 }
    : phase === 1 ? { run: "r2", state: "training", step: 1, total: 6, elapsed: 1, message: "", loss: [0.9], loss_from: 0 }
    : { run: "r2", state: "paused", step: 2, total: 6, message: "", loss: [0.8], loss_from: 1, paused: { reason: "user", step: 2, preview: "cats_preview.safetensors", checkpoint: true } };
  const { button, off } = await open(f);
  button.click();
  await wait(60);
  click("Skip to training").click();
  await wait(20);
  click("Start training").click();
  await wait(1400);
  click("Pause").click();
  await wait(20);
  assert.ok(text().includes("Pausing at the end of this step"), "the controls' message is beside the controls");
  tab("Results").click();
  await wait(20);
  assert.ok(!text().includes("Pausing at the end of this step"), "and not with the graph");
  tab("Train").click();
  await wait(1400);
  assert.ok(f.calls.some((c) => c[0] === "pause"));
  assert.ok(text().includes("paused at step 2"));
  assert.ok(click("Resume") && !click("Resume").hidden && !click("Preview now").hidden);
  click("Stop").click();
  await wait(30);
  const ask = [...document.querySelectorAll(".cx-modal")].pop();
  assert.match(ask.textContent, /at step 2 of \d for good\? It cannot be carried on/);
  assert.ok(!f.calls.some((c) => c[0] === "stop"), "asked first");
  const stops = f.api.trainStop;
  f.api.trainStop = async () => { throw new Error("The backend does not answer."); };
  [...ask.querySelectorAll("button")].find((x) => x.textContent === "Stop").click();
  await wait(40);
  assert.match(document.body.textContent, /was not stopped: The backend does not answer/);
  assert.ok(!click("Resume").hidden, "it is still paused, and the screen says so");
  f.api.trainStop = stops;
  click("Stop").click();
  await wait(30);
  [...[...document.querySelectorAll(".cx-modal")].pop().querySelectorAll("button")].find((x) => x.textContent === "Stop").click();
  await wait(40);
  assert.ok(f.calls.some((c) => c[0] === "stop"));
  assert.ok(text().includes("Training stopped."));
  off();
});

test("Restore and continue is offered for a failed run, goes away while it carries on, and comes back if it fails again", async () => {
  const f = fake();
  let failed = true, phase = 0;
  const rec = () => ({ run: "r9", state: "error", steps: 51, total: 6, set: "cats", loss: [0.5], error: "boom", resumable: failed, settings: {} });
  f.api.trainRuns = async () => (phase === 1 ? [] : [{ run: "r9", name: "cats", set: "cats", state: "error", steps: 51, total: 6 }]);
  f.api.trainRunRecord = async () => rec();
  f.api.trainStart = async () => { phase = 1; return "pid"; };
  f.api.trainRun = async () => phase === 0 ? { run: "r9", started: 5, state: "error", step: 51, total: 6, loss: [], loss_from: 0 }
    : phase === 1 ? { run: "r9", started: 9, state: "training", step: 52, total: 6, elapsed: 1, loss: [], loss_from: 0 }
    : { run: "r9", started: 9, state: "error", step: 53, total: 6, error: "again", loss: [], loss_from: 0 };
  const { button, off } = await open(f);
  button.click();
  await wait(60);
  tab("Results").click();
  await wait(60);
  assert.ok(click("Restore and continue") && !click("Restore and continue").hidden);
  click("Restore and continue").click();
  await wait(1300);
  assert.equal(f.calls.filter((c) => c[0] === "plan").pop()[2].resume, "r9");
  assert.ok(!click("Restore and continue") || click("Restore and continue").hidden, "hidden while it carries on");
  phase = 2;
  await wait(1500);
  assert.ok(click("Restore and continue") && !click("Restore and continue").hidden, "offered again after the next failure");
  off();
});

test("Results: a finished run has a Download LoRA button that saves the file under its own name", async () => {
  const f = fake();
  const saved = [];
  f.app.dom.saveBlob = (blob, name) => saved.push(name);
  f.api.trainLoraUrl = (id) => `/lora/${id}`;
  f.api.trainRuns = async () => [{ run: "r5", name: "cats", set: "cats", state: "done", steps: 10, total: 10, lora: "cats_lora.safetensors" }];
  f.api.trainRunRecord = async () => ({ run: "r5", state: "done", steps: 10, total: 10, set: "cats", loss: [0.2], lora: "cats_lora.safetensors", settings: {} });
  const realFetch = globalThis.fetch;
  globalThis.fetch = async (url) => (String(url) === "/lora/r5" ? { ok: true, blob: async () => new Blob(["w"]) } : realFetch(url));
  try {
    const { button, off } = await open(f);
    button.click();
    await wait(60);
    tab("Results").click();
    await wait(80);
    assert.ok(click("Download LoRA"));
    click("Download LoRA").click();
    await wait(60);
    assert.deepEqual(saved, ["cats_lora.safetensors"]);
    off();
  } finally { globalThis.fetch = realFetch; }
});

test("Results: steps and the preview can be picked and downloaded, not only the final file", async () => {
  const f = fake();
  const urls = [], saved = [];
  f.app.dom.saveBlob = (blob, name) => saved.push(name);
  f.api.trainLoraUrl = (id, file) => `/lora/${id}?file=${file || ""}`;
  f.api.trainRuns = async () => [{ run: "r6", name: "cats", set: "cats", state: "stopped", steps: 120, total: 500 }];
  f.api.trainRunRecord = async () => ({ run: "r6", state: "stopped", steps: 120, total: 500, set: "cats", loss: [0.2], lora: "", files: ["cats_step50.safetensors", "cats_step100.safetensors", "cats_preview.safetensors"], settings: {} });
  const realFetch = globalThis.fetch;
  globalThis.fetch = async (url) => { urls.push(String(url)); return String(url).startsWith("/lora/") ? { ok: true, blob: async () => new Blob(["w"]) } : realFetch(url); };
  try {
    const { button, off } = await open(f);
    button.click();
    await wait(60);
    tab("Results").click();
    await wait(80);
    const pick = [...document.querySelectorAll("select")].find((s) => [...s.options].some((o) => o.textContent === "Step 100"));
    assert.ok(pick, "a choice of files");
    pick.value = "cats_step100.safetensors";
    pick.dispatchEvent(new window.Event("change", { bubbles: true }));
    await wait(20);
    click("Download LoRA").click();
    await wait(60);
    assert.deepEqual(saved, ["cats_step100.safetensors"]);
    assert.ok(urls.includes("/lora/r6?file=cats_step100.safetensors"));
    off();
  } finally { globalThis.fetch = realFetch; }
});

test("Results: a run shows the time per step and the time spent in all, restarts included", async () => {
  const f = fake();
  let n = 0;
  f.api.trainRun = async (since) => {
    n += 1;
    if (n < 3) return { run: "", state: "idle", loss: [], loss_from: 0 };
    return { run: "r7", state: "training", step: 4, total: 100, elapsed: 125, message: "", loss: [0.9, 0.8, 0.7, 0.6].slice(since), loss_from: since, times: [null, 3.5, 3.3, 3.4].slice(since), step_seconds: 3.4, last_step_seconds: 3.4 };
  };
  const { button, off } = await open(f);
  button.click();
  await wait(60);
  click("Skip to training").click();
  await wait(20);
  click("Start training").click();
  await wait(1800);
  tab("Results").click();
  await wait(40);
  const t = text();
  assert.ok(t.includes("3.4 s per step on average"), "the per-step time");
  assert.ok(t.includes("2 min 5 s spent in all, the restarts included"), "the total");
  assert.ok(t.includes("about 5 min 26 s left"), "the estimate comes from the step time");
  assert.equal(document.querySelectorAll(".cx-chart").length, 2, "a graph of the step times beside the loss");
  off();
});

test("Data step: results whose rating may be from another video are marked, not hidden", async () => {
  const f = fake();
  f.api.trainRated = async () => ({ results: [{ label: "liked", media: { type: "output", subfolder: "", filename: "x.mp4" }, caption: "a red fox", doubtful: true }, { label: "liked", media: { type: "output", subfolder: "", filename: "y.mp4" }, caption: "a cat" }], counts: { liked: 2 }, doubtful: 1 });
  const { button, off } = await open(f);
  button.click();
  await wait(60);
  const rated = [...document.querySelectorAll("button")].find((b) => /rated|results/i.test(b.textContent) && /Add|Use|Open/i.test(b.textContent));
  if (rated) rated.click();
  await wait(60);
  assert.ok(text().includes('1 marked "old rating?"'), "the count is shown, and nothing is hidden");
  off();
});

test("Steps: no tabs; with no media the way on to training is closed, and Results leads back to the set and its tags", async () => {
  const f = fake();
  f.doc.items = [];
  const { button, off } = await open(f);
  button.click();
  await wait(60);
  assert.ok(!document.querySelector("[role=tab], [role=tablist]"), "no tab strip");
  assert.ok(text().includes("1 / 4"), "the step says where it is");
  assert.ok(click("Next: tags").disabled && click("Skip to training").disabled, "no media, no training");
  click("See results").click();
  await wait(40);
  assert.ok(click("Prepare a set") && click("Fix tags"), "back to the set or its tags while a run goes on");
  click("Fix tags").click();
  await wait(40);
  assert.ok(text().includes("1 / 4"), "an empty set sends you to add media first");
  off();
});

test("Tags go into the set they were asked for, in the way chosen then, also when the window was closed or another set is open", async () => {
  const f = fake(), taken = [];
  let job = { state: "running", done: 0, total: 1, results: {}, set: "cats", mode: "add", taken: false };
  f.api.trainAutotagState = async () => ({ ...job });
  f.api.trainAutotagTaken = async () => { taken.push(1); job.taken = true; return { ok: true }; };
  const { button, off } = await open(f);
  button.click();
  await wait(60);
  click("Next: tags").click();
  await wait(40);
  click("Replace", document.querySelector('[aria-label="With existing tags"]') || document).click();       // changed while it runs: the job keeps what it was started with
  button.click();                                       // the window is closed, the job ends
  job = { ...job, state: "done", done: 1, results: { aaaaaaaaaaaa: ["dog"] } };
  await wait(40);
  button.click();
  await wait(80);
  const saves = f.calls.filter((x) => x[0] === "save");
  assert.deepEqual(saves.map((x) => [x[1], x[2].items[0].caption]), [["cats", "cat, grey, dog"]]);
  assert.equal(taken.length, 1, "and once only");
  // another set is open: the results still go to their own
  job = { ...job, set: "dogs", mode: "replace", taken: false };
  button.click(); await wait(40); button.click(); await wait(80);
  off();
  const last = f.calls.filter((x) => x[0] === "save").pop();
  assert.deepEqual([last[1], last[2].items[0].caption], ["dogs", "dog"]);
});

test("tags that could not be written stay on offer; a deleted set lets go of them; a set that cannot be deleted says so", async () => {
  const f = fake(), taken = [], job = { state: "done", done: 1, total: 1, results: { aaaaaaaaaaaa: ["dog"] }, set: "dogs", mode: "add", taken: false };
  f.api.trainAutotagState = async () => ({ ...job });
  f.api.trainAutotagTaken = async () => { taken.push(1); job.taken = true; return { ok: true }; };
  const real = f.api.trainSet;
  let status = 502;
  f.api.trainSet = async (name) => { if (name === "dogs") throw Object.assign(new Error("no answer"), { status }); return real(name); };
  f.api.trainDeleteSet = async () => { throw new Error("the server is away"); };
  const { button, off } = await open(f);
  button.click(); await wait(80);
  assert.equal(taken.length, 0);
  assert.match(document.body.textContent, /could not be put into dogs.*no answer \(They are kept/);
  click("Delete set").click(); await wait(20);
  click("Delete", document.querySelector('[role="dialog"] .cx-modal-actions') || document).click(); await wait(20);
  button.click(); await wait(40);
  status = 404;
  button.click(); await wait(80);
  assert.equal(taken.length, 1);
  off();
});

test("Tagging that was stopped gives the tags it had made, once", async () => {
  const f = fake(), taken = [];
  const job = { state: "cancelled", done: 1, total: 2, results: { aaaaaaaaaaaa: ["dog"] }, set: "cats", mode: "add", taken: false };
  f.api.trainAutotagState = async () => ({ ...job });
  f.api.trainAutotagTaken = async () => { taken.push(1); job.taken = true; return { ok: true }; };
  const { button, off } = await open(f);
  button.click(); await wait(80); button.click(); await wait(40); button.click(); await wait(80);
  assert.deepEqual(f.calls.filter((x) => x[0] === "save").map((x) => x[2].items[0].caption), ["cat, grey, dog"]);
  assert.equal(taken.length, 1);
  assert.match(document.body.textContent, /Tagging was stopped\. Tagged 1 item/);
  off();
});

test("A page opened while the set is being sent shows it, and Stop works from there", async () => {
  const f = fake();
  f.api.trainRun = async () => ({ run: "send1", state: "queued", message: "Sending 1 of 2 to the backend", loss: [], loss_from: 0, step: 0, total: 50 });
  const { button, off } = await open(f);
  button.click();
  await wait(80);
  assert.ok(text().includes("Sending 1 of 2"));
  [...document.querySelectorAll("button")].find((b) => /^Stop/.test(b.textContent.trim())).click();
  await wait(40);
  assert.ok(f.calls.some((x) => x[0] === "stop"));
  off();
});

const pausedRun = (extra = {}) => ({ run: "r9", set: "cats", state: "paused", step: 4, total: 9, elapsed: 3, message: "", loss: [0.9], loss_from: 0, paused: { reason: "user", step: 4, preview: "cats_preview.safetensors", checkpoint: true }, ...extra });

test("Resume carries on with the set the training began with, also when another set is open", async () => {
  const f = fake();
  f.api.trainSets = async () => ({ sets: [{ name: "dogs", count: 2 }, { name: "cats", count: 2 }] });
  f.api.trainSet = async (name) => ({ ...structuredClone(f.doc), name, settings: { steps: name === "cats" ? 9 : 5, preview_strength: name === "cats" ? 0.7 : 0.2 }, trigger: name });
  f.api.trainRun = async () => pausedRun();
  const strengths = [];
  f.app.runner = { preview: async (o) => { strengths.push(o.strength); return { error: "x" }; } };
  const { button, off } = await open(f);
  button.click();
  await wait(80);
  click("Preview now").click();
  await wait(40);
  assert.deepEqual(strengths, [0.7], "the preview strength is the trained set's");
  click("Resume").click();
  await wait(60);
  const plan = f.calls.find((c) => c[0] === "plan");
  assert.equal(plan[1], "cats");
  assert.equal(plan[2].steps, 9);
  assert.equal(plan[2].trigger, "cats");
  off();
});

test("Resume says so when the set of the training is gone, and starts nothing", async () => {
  const f = fake();
  f.api.trainSet = async (name) => { if (name === "gone") throw new Error("no such set"); return structuredClone(f.doc); };
  f.api.trainRun = async () => pausedRun({ set: "gone" });
  const { button, off } = await open(f);
  button.click();
  await wait(80);
  click("Resume").click();
  await wait(60);
  assert.ok(!f.calls.some((c) => c[0] === "plan" || c[0] === "queue"));
  assert.match(text(), /The set "gone" this training learns from cannot be read any more/);
  off();
});

test("Stop during a preview ends only the preview's own run, not a generation the preview waits for", async () => {
  const f = fake();
  let cancels = 0, queue = null;
  f.app.generate = { cancel: () => { cancels += 1; } };
  f.app.runner = { preview: async ({ wanted, onQueued }) => { if (!queue) return { busy: true, error: "waits" }; onQueued(); await queue; return { error: wanted() ? "x" : "stopped" }; } };
  f.api.trainRun = async () => pausedRun();
  const { button, off } = await open(f);
  button.click();
  await wait(80);
  click("Preview now").click();
  await wait(30);
  click("Stop").click();
  await wait(30);
  [...[...document.querySelectorAll(".cx-modal")].pop().querySelectorAll("button")].find((x) => x.textContent === "Stop").click();
  await wait(30);
  assert.equal(cancels, 0, "the person's own generation goes on");
  off();
  let finish;
  queue = new Promise((r) => { finish = r; });
  const again = await open(f);
  again.button.click();
  await wait(80);
  click("Preview now").click();
  await wait(30);
  click("Stop").click();
  await wait(30);
  [...[...document.querySelectorAll(".cx-modal")].pop().querySelectorAll("button")].find((x) => x.textContent === "Stop").click();
  await wait(30);
  assert.equal(cancels, 1, "a preview that runs is ended");
  finish();
  again.off();
});

test("a backend that restarted during a training ends it on screen, one that is only out of reach does not", async () => {
  const f = fake();
  let answer = { run: "r9", set: "cats", state: "training", step: 3, total: 9, elapsed: 3, message: "", loss: [0.9], loss_from: 0 };
  f.api.trainRun = async () => answer;
  const { button, off } = await open(f);
  button.click();
  await wait(80);
  answer = { run: "", state: "idle", loss: [], loss_from: 0, no_backend: true };
  await wait(6300);
  assert.ok(!text().includes("The backend restarted"));
  answer = { run: "", state: "idle", loss: [], loss_from: 0 };
  await wait(5600);
  assert.ok(text().includes("The backend restarted, so this training ended there."));
  assert.ok(click("Start training"), "a new one can be started");
  off();
});

test("the footer keeps every control in its place: Pause can be used once the run trains, is greyed once pressed, and becomes Resume", async () => {
  const f = fake();
  let state = "idle";
  f.api.trainRun = async (since) => (state === "idle" ? { run: "", state, loss: [], loss_from: 0 } : { run: "r1", state, step: 2, total: 5, elapsed: 4, message: "", loss: [], loss_from: since, ...(state === "paused" ? { paused: { step: 2, preview: "x.safetensors", reason: "asked" } } : {}) });
  f.api.trainPause = async () => { f.calls.push(["pause"]); };
  const { button, off } = await open(f);
  button.click();
  await wait(60);
  click("Skip to training").click();
  await wait(20);
  const labels = () => [...document.querySelectorAll(".cx-modal button")].map((b) => b.textContent.trim()).slice(-4), at = (n) => [...document.querySelectorAll(".cx-modal button")].slice(-4)[n];
  assert.deepEqual(labels(), ["Pause", "Stop", "Preview now", "Start training"]);
  assert.deepEqual([0, 1, 2, 3].map((n) => at(n).disabled), [true, true, true, false]);
  click("Start training").click();
  state = "training";
  await wait(1200);
  assert.deepEqual(labels(), ["Pause", "Stop", "Preview now", "Training…"]);
  assert.deepEqual([0, 1, 2, 3].map((n) => at(n).disabled), [false, false, true, true]);
  at(0).click();
  await wait(20);
  assert.equal(at(0).disabled, true, "pressed once");
  assert.ok(f.calls.some((c) => c[0] === "pause"));
  state = "paused";
  await wait(1200);
  assert.deepEqual(labels(), ["Resume", "Stop", "Preview now", "Start training"]);
  assert.deepEqual([0, 1, 2, 3].map((n) => at(n).disabled), [false, false, false, true]);
  off();
});

test("a run this tab followed is followed again after a reload, with the window closed; another tab leaves it alone", async () => {
  const once = async (mine) => {
    const kept = new Map(mine ? [["fp.training.mine", mine]] : []);
    globalThis.sessionStorage = { getItem: (k) => kept.get(k) ?? null, setItem: (k, v) => kept.set(k, v) };
    const f = fake(), made = [];
    f.app.project = { project: { id: "P" } };
    f.app.runner = { preview: async (x) => { made.push(x.lora); return { error: "x" }; } };
    f.api.trainRun = async () => ({ run: "r1", set: "cats", state: "paused", step: 2, total: 5, elapsed: 4, message: "", loss: [], loss_from: 0, paused: { step: 2, preview: "step2.safetensors", reason: "preview" } });
    const { off } = await open(f);
    await wait(60);
    off();
    return made;
  };
  assert.deepEqual(await once("r1"), ["step2.safetensors"]);
  assert.deepEqual(await once(""), []);
  assert.deepEqual(await once("older"), []);
  const real = globalThis.localStorage;
  globalThis.localStorage = { getItem: (k) => (k === "fp.training.held" ? "r1" : null), setItem() {}, removeItem() {} };
  assert.deepEqual(await once("r1"), [], "a pause the person pressed during that preview still holds after the reload");
  globalThis.localStorage = real;
  delete globalThis.sessionStorage;
});

test("a set that could not be saved keeps its edits for the next save, and nothing that reads the saved set starts", async () => {
  const { makeSession } = await import("./state.js");
  const saved = []; let down = true, reads = 0;
  const api = { trainSets: async () => ({ sets: [] }), trainSet: async (name) => { reads += 1; return { name, trigger: "", items: [] }; }, trainAdd: async () => assert.fail("added to the older set"),
    trainSaveSet: async (name, d) => { if (down) throw new TypeError("no network"); saved.push([name, d.trigger]); } };
  const s = makeSession(api);
  await s.open("cats");
  s.edit((d) => { d.trigger = "mycat"; });
  await assert.rejects(s.stored(), /could not be saved/);
  await assert.rejects(s.add([]), /could not be saved/);
  await s.open("dogs"); await s.reload();
  assert.deepEqual([s.name, s.doc.trigger, reads], ["cats", "mycat", 1]);
  down = false;
  await s.stored();
  assert.deepEqual(saved, [["cats", "mycat"]]);
  await s.open("dogs");
  assert.equal(s.name, "dogs");
});

test("an edit the server refused is told once and does not hold the set open", async () => {
  const { makeSession } = await import("./state.js");
  const s = makeSession({ trainSet: async (name) => ({ name }), trainSaveSet: async () => { throw Object.assign(new Error("No such set"), { status: 404 }); } });
  await s.open("cats");
  s.edit(() => {});
  await s.flush();
  assert.match(s.error, /No such set/);
  await s.open("dogs");
  assert.equal(s.name, "dogs");
});

test("what is typed last is saved when the page closes: a save on its way goes again, a big set asks for a moment", async () => {
  const { makeSession } = await import("./state.js");
  const sent = [];
  const s = makeSession({ trainSet: async () => ({ items: [{ caption: "" }] }), trainSaveSet: (name, doc, keep) => { sent.push([doc.items[0].caption.length, keep]); return new Promise(() => {}); } });
  await s.open("cats");
  assert.equal(s.leave(), false);
  assert.deepEqual(sent, [], "nothing to save");
  s.edit((d) => { d.items[0].caption = "grey"; });
  s.flush();                                         // on its way, and never answered
  assert.equal(s.leave(), false);
  s.edit((d) => { d.items[0].caption = "x".repeat(70000); });
  assert.equal(s.leave(), true);
  assert.deepEqual(sent, [[4, false], [4, true], [70000, false]]);
});

test("the Training window leaves the field being typed in when the page closes", async () => {
  const f = fake(), { button, off } = await open(f);
  button.click(); await wait();
  f.app.dom.blur();
  const field = document.createElement("input");
  let left = 0;
  field.addEventListener("blur", () => { left += 1; });
  document.body.append(field); field.focus();
  window.dispatchEvent(new window.Event("pagehide"));
  assert.equal(left, 1);
  field.remove(); off();
});

test("a training can be paused and stopped while an empty set is open, and with no set at all; deleting its set says what that costs", async () => {
  for (const sets of [[{ name: "empty", count: 0 }], []]) {
    const f = fake();
    f.api.trainSets = async () => ({ sets });
    f.api.trainSet = async (name) => ({ name, trigger: "", settings: {}, items: [] });
    f.api.trainRun = async () => ({ run: "r1", set: "empty", state: "training", step: 2, total: 9, loss: [0.4], loss_from: 0, message: "" });
    f.api.trainDeleteSet = async () => ({ deleted: true });
    const { button, off } = await open(f);
    button.click(); await wait(80);
    click("See results").click(); await wait();
    click("Prepare a set").click(); await wait();
    if (sets.length) {
      click("Delete set").click(); await wait();
      const ask = [...document.querySelectorAll('[role="dialog"]')].pop();
      assert.match(ask.textContent, /without it, that training cannot carry on/);
      click("Cancel", ask).click(); await wait();
    }
    click("Skip to training").click(); await wait();
    assert.deepEqual([click("Pause").disabled, click("Stop").disabled], [false, false]);
    click("Stop").click(); await wait();
    assert.ok(f.calls.some((x) => x[0] === "stop") || /Stop/.test([...document.querySelectorAll('[role="dialog"]')].pop().textContent));
    off(); document.querySelectorAll('[role="dialog"]').forEach((n) => n.remove());
  }
});

test("a set name that is not allowed is said while it can still be changed", async () => {
  const f = fake(), made = [];
  f.api.trainCreateSet = async (name) => { made.push(name); return { name, items: [], settings: {} }; };
  const { button, off } = await open(f);
  button.click(); await wait(80);
  click("New set").click(); await wait();
  const ask = [...document.querySelectorAll('[role="dialog"]')].pop(), input = ask.querySelector("input");
  assert.match(ask.textContent, /up to 60/);
  for (const [name, says] of [["my/style", /Use letters/], ["x".repeat(61), /Use letters/], ["cats", /already/]]) {
    input.value = name; click("Create", ask).click(); await wait(5);
    assert.match(ask.querySelector(".cx-field-error").textContent, says);
    assert.equal(input.value, name);
  }
  assert.deepEqual(made, []);
  click("Cancel", ask).click(); await wait();
  off();
});

test("a rated result is called by its project and its prompt, never by the code its file is named with", async () => {
  const { nameOfItem, nameOfResult } = await import("./state.js"), { ratedEntry } = await import("./data.js");
  const code = `${"ab12".repeat(16)}.mp4`;
  assert.equal(ratedEntry({ media: { filename: code }, label: "liked", project_name: "Trip", prompt_text: "a boat on a lake" }).name, "Trip: a boat on a lake");
  assert.equal(nameOfResult("Trip", "word ".repeat(20)).length < 60, true);
  assert.equal(nameOfItem({ name: code, src: {}, caption: "a boat" }), "a boat");
  assert.equal(nameOfItem({ name: "", src: { kind: "output", filename: code }, caption: "" }), "Result");
  assert.equal(nameOfItem({ name: "cat.png", src: {} }), "cat.png");
});

test("a failed run that cannot be carried on stays failed and says why; its record comes back", async () => {
  const f = fake();
  f.api.trainRuns = async () => [{ run: "r9", name: "cats", set: "gone", state: "error", steps: 51, total: 60, resumable: true }];
  f.api.trainRunRecord = async () => ({ run: "r9", state: "error", steps: 51, total: 60, set: "gone", loss: [0.5], error: "boom", resumable: true, settings: {} });
  f.api.trainSet = async () => { throw new Error("no such set"); };
  const { button, off } = await open(f);
  button.click();
  await wait(60);
  tab("Results").click();
  await wait(60);
  click("Restore and continue").click();
  await wait(60);
  assert.match(document.body.textContent, /not carried on: The set "gone"/);
  assert.ok(click("Restore and continue"), "it can be tried again");
  assert.doesNotMatch(text(), /Paused at step/);
  tab("Train").click();
  await wait(20);
  assert.ok(!click("Stop") || click("Stop").disabled, "nothing to stop");
  off();
});

test("an answer that comes after another set was opened never lands in that one, and an edit made meanwhile stays", async () => {
  const { makeSession } = await import("./state.js");
  const sets = { cats: [{ id: "c1" }], dogs: [{ id: "d1" }] }, saved = [];
  let answer = null;
  const s = makeSession({ trainSets: async () => ({ sets: [] }), trainSet: async (name) => ({ name, trigger: "", items: sets[name].map((x) => ({ ...x })) }),
    trainSaveSet: async (name, d) => { saved.push([name, d.trigger, d.items.map((i) => i.id)]); },
    trainAdd: (name) => new Promise((r) => { answer = () => r({ set: { name, trigger: "", items: [...sets[name], { id: "new" }] }, added: 1 }); }) });
  await s.open("cats");
  let adding = s.add([{}]);
  await wait(5);
  await s.open("dogs");
  answer(); await adding;
  assert.deepEqual([s.name, s.doc.items.map((i) => i.id)], ["dogs", ["d1"]]);
  adding = s.add([{}]);
  await wait(5);
  s.edit((d) => { d.trigger = "mydog"; });
  answer(); await adding;
  await s.flush();
  assert.deepEqual(saved.pop(), ["dogs", "mydog", ["d1", "new"]]);
});
